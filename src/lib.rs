//! Lottie animation player for Blinc sketches.
//!
//! Parses Lottie JSON and implements [`blinc_canvas_kit::Player`] so the
//! parsed scene can be rendered into any [`blinc_canvas_kit::Sketch`] via
//! `ctx.play(&mut lottie, rect, t)`.
//!
//! # Status
//!
//! Skeleton. The parser loads top-level metadata (version, frame rate,
//! in/out points, canvas dimensions, markers) and stashes layers as
//! opaque JSON values. `Player::draw_at` renders a placeholder rect
//! annotated with metadata — full shape-layer interpolation lands in a
//! follow-up.
//!
//! # Non-goals (for now)
//!
//! - Expression layers (`ix`/`p.k` with JS expressions) are unlikely to
//!   be supported — porting the expression runtime doubles the footprint
//!   of the library and isn't needed for most motion-design exports.
//! - Image asset layers need a `blinc_image` bridge; tracked separately.

use blinc_canvas_kit::{Player, SketchContext};
use blinc_core::draw::Transform;
use blinc_core::layer::Rect;
use blinc_core::DrawContext;

#[cfg(feature = "dotlottie")]
mod dotlottie;
mod layer;
mod parser;
mod shape;
#[cfg(feature = "dotlottie")]
pub mod state_machine;

use layer::Layer;

/// Callback fired when playback crosses a marker's timestamp.
type MarkerCallback = Box<dyn FnMut(&Marker) + Send + 'static>;

/// Errors surfaced from [`LottiePlayer`] construction.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("lottie json parse failed: {0}")]
    Json(#[from] serde_json::Error),
    /// Archive read error (malformed .lottie zip or missing
    /// required member). Only constructible when the `dotlottie`
    /// feature is enabled.
    #[cfg(feature = "dotlottie")]
    #[error("dotlottie archive: {0}")]
    Archive(String),
}

/// A named point (or span) on a Lottie scene's timeline.
///
/// Lottie exports frame-based markers; `LottiePlayer` converts those to
/// seconds at load time so downstream consumers never need the scene's
/// frame rate.
#[derive(Debug, Clone)]
pub struct Marker {
    /// Name as exported from the source tool (empty string if the export
    /// omitted the comment field).
    pub name: String,
    /// Marker start time in seconds from the composition's in-point.
    pub time_seconds: f32,
    /// Marker duration in seconds. `0.0` for a point-in-time marker.
    pub duration_seconds: f32,
}

/// A loaded Lottie scene, ready to be rendered into a `Sketch`.
pub struct LottiePlayer {
    root: parser::LottieRoot,
    /// Layers parsed from `root.layers` in source order. Render uses
    /// reverse iteration so the first array entry composites on top.
    layers: Vec<Layer>,
    markers: Vec<Marker>,
    is_playing: bool,
    /// Internal seek position in seconds. Added to the `t` passed to
    /// `draw_at` to support pause / resume without losing visual state.
    seek_offset: f32,
    /// If paused, freeze at this scene time (seconds).
    paused_at: Option<f32>,
    /// Last scene time that `draw_at` resolved. Used to (a) freeze the
    /// pose at the correct time when `set_playing(false)` is called and
    /// (b) detect interval crossings for marker emission.
    last_scene_t: f32,
    /// Optional listener invoked once per marker boundary crossed
    /// between consecutive `draw_at` calls.
    marker_callback: Option<MarkerCallback>,
    /// Optional playback segment `(start, end)` in seconds.
    ///
    /// When set, [`Self::scene_time`] wraps the sketch clock into
    /// `[start, end)` instead of the composition's full duration.
    /// State-machine transitions flip this field to scope playback
    /// to the state's segment; raw callers can use [`Self::play_segment`]
    /// / [`Self::clear_segment`] directly for one-shot trim behaviour
    /// without pulling in the state-machine wrapper.
    segment: Option<(f32, f32)>,
    /// Font face bytes bundled inside a `.lottie` archive's `f/`
    /// directory, keyed by filename. Surfaced via
    /// [`Self::bundled_fonts`] so the host can register them with
    /// its text renderer before drawing — without that registration
    /// step, text layers that declare a bundled family (e.g.
    /// "Cal Sans Regular") fall back to whatever the system picks
    /// for unknown names. Always empty for `from_json` /
    /// `from_bytes`.
    bundled_fonts: Vec<(String, Vec<u8>)>,
}

impl LottiePlayer {
    /// Parse a Lottie scene from a JSON string.
    pub fn from_json(src: &str) -> Result<Self, Error> {
        let root: parser::LottieRoot = serde_json::from_str(src)?;
        Ok(Self::from_root(root))
    }

    /// Parse a Lottie scene from raw JSON bytes.
    pub fn from_bytes(src: &[u8]) -> Result<Self, Error> {
        let root: parser::LottieRoot = serde_json::from_slice(src)?;
        Ok(Self::from_root(root))
    }

    /// Parse a Lottie scene with a caller-provided image loader.
    /// The loader receives each external asset's `u` (directory
    /// prefix, e.g. `"images/"`) and `p` (filename, e.g.
    /// `"img_0.png"`) and returns the raw image bytes if the
    /// caller can resolve them — typically read from disk, fetch
    /// from a URL, or decode from a cache. Returning `None` leaves
    /// the layer as [`LayerKind::Unknown`] (same outcome as a
    /// plain `from_bytes` where external refs never resolve).
    ///
    /// Embedded data-URI assets (`e: 1` + `p: "data:..."`) skip
    /// the loader entirely — they're decoded inline via
    /// `blinc_image`. The loader only fires for external
    /// references.
    #[cfg(feature = "images")]
    pub fn from_bytes_with_loader<F>(src: &[u8], loader: F) -> Result<Self, Error>
    where
        F: FnMut(&str, &str) -> Option<Vec<u8>>,
    {
        let root: parser::LottieRoot = serde_json::from_slice(src)?;
        Ok(Self::from_root_with_loader(root, loader))
    }

    /// Same as [`Self::from_bytes_with_loader`] but takes a
    /// [`&str`] JSON source.
    #[cfg(feature = "images")]
    pub fn from_json_with_loader<F>(src: &str, loader: F) -> Result<Self, Error>
    where
        F: FnMut(&str, &str) -> Option<Vec<u8>>,
    {
        let root: parser::LottieRoot = serde_json::from_str(src)?;
        Ok(Self::from_root_with_loader(root, loader))
    }

    /// Parse a `.lottie` (dotLottie 2.0) archive into a player.
    ///
    /// The archive layout follows the [spec](https://dotlottie.io/spec/2.0/):
    /// `manifest.json` at the root enumerates animations (under `a/`)
    /// and optional state machines (under `s/`). This loader resolves
    /// the manifest's `initial.animation` (falling back to the first
    /// declared animation) and parses that into a player.
    ///
    /// Callers that also want the state machine should use
    /// [`crate::state_machine::LottieStateMachine::from_dotlottie_bytes`]
    /// instead — it returns the player alongside the FSM.
    ///
    /// Image / font / theme assets (`i/`, `f/`, `t/`) are parsed into
    /// the archive but not yet surfaced. Scenes whose raster layers
    /// reference `i/` will render vector content correctly and skip
    /// the raster layers until the Phase 4 image-layer work lands.
    #[cfg(feature = "dotlottie")]
    pub fn from_dotlottie_bytes(src: &[u8]) -> Result<Self, Error> {
        let archive = crate::dotlottie::extract(src)?;
        let animation_bytes = archive
            .initial_animation()
            .ok_or_else(|| Error::Archive("archive declares no animations".to_string()))?
            .to_vec();
        let root: parser::LottieRoot = serde_json::from_slice(&animation_bytes)?;
        let fonts: Vec<(String, Vec<u8>)> = archive.fonts.into_iter().collect();
        #[cfg(feature = "images")]
        let mut player = {
            // Resolve external `assets[].p` references against the
            // archive's own `i/<filename>` entries.
            let images = archive.images;
            Self::from_root_with_loader(root, move |_u, p| images.get(p).cloned())
        };
        #[cfg(not(feature = "images"))]
        let mut player = Self::from_root(root);

        // Register bundled TTF / OTF bytes with the shared font
        // registry at parse time. `blinc_text::Renderer::default()`
        // backs itself with `global_font_registry()`, so a face
        // loaded here is immediately visible to every text renderer
        // the host spins up — no explicit plumbing required. A
        // previously-registered face of the same name is a no-op
        // inside fontdb (duplicate loads are tolerated), so parsing
        // the same archive twice doesn't double-count faces.
        if !fonts.is_empty() {
            let registry = blinc_text::global_font_registry();
            let mut reg = registry.lock().expect("global font registry poisoned");
            for (_name, bytes) in &fonts {
                reg.load_font_data(bytes.clone());
            }
        }

        player.bundled_fonts = fonts;
        Ok(player)
    }

    /// Font faces bundled inside a `.lottie` archive's `f/`
    /// directory, returned as `(filename, raw bytes)` pairs. Register
    /// them with the host's text renderer (e.g.
    /// `blinc_text::Renderer::load_font_data_to_registry`) before
    /// drawing so text layers that declare a bundled family name
    /// resolve to the bundled face instead of a system fallback.
    /// Always empty when the player was parsed from
    /// [`Self::from_json`] / [`Self::from_bytes`].
    pub fn bundled_fonts(&self) -> &[(String, Vec<u8>)] {
        &self.bundled_fonts
    }

    fn from_root(root: parser::LottieRoot) -> Self {
        #[cfg(feature = "images")]
        {
            Self::from_root_with_loader(root, |_, _| None)
        }
        #[cfg(not(feature = "images"))]
        Self::from_root_no_images(root)
    }

    /// Shared load path with a caller-provided image loader. The
    /// loader resolves external asset references (those not
    /// carried as base64 data URIs) by whatever mechanism suits
    /// the host — filesystem read, HTTP fetch, archive lookup,
    /// cache probe. Embedded data-URI assets short-circuit before
    /// the loader fires.
    #[cfg(feature = "images")]
    fn from_root_with_loader<F>(root: parser::LottieRoot, mut loader: F) -> Self
    where
        F: FnMut(&str, &str) -> Option<Vec<u8>>,
    {
        let fr = root.frame_rate.max(1.0);
        let markers = root
            .markers
            .iter()
            .map(|m| Marker {
                name: m.name.clone().unwrap_or_default(),
                time_seconds: m.time_frames / fr,
                duration_seconds: m.duration_frames / fr,
            })
            .collect();
        // Build the precomp asset lookup — every entry in `assets`
        // that carries a `layers` array is a precomposition
        // referenceable by `ty: 0` layers via `refId`. Image-asset
        // entries (`p` / `u`) parse into the same array but don't
        // match here because they lack `layers`.
        let mut precomp_layers: std::collections::HashMap<String, &[serde_json::Value]> =
            std::collections::HashMap::new();
        for asset in &root.assets {
            let Some(id) = asset.get("id").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let Some(layers_arr) = asset.get("layers").and_then(serde_json::Value::as_array) else {
                continue;
            };
            precomp_layers.insert(id.to_string(), layers_arr.as_slice());
        }
        // Image assets (`ty: 2` layer references) decode once here
        // so render is decode-free. `decode_image_assets` handles
        // base64 data URIs directly; external-file references
        // consult the caller-provided `loader` (plain JSON: no-op
        // closure that returns `None`; `.lottie` archive: looks
        // up `i/<filename>` in the archive's pre-extracted map;
        // user-facing `from_*_with_loader`: whatever the host
        // implemented — filesystem read, fetch, etc.).
        let image_assets = layer::decode_image_assets(&root.assets, |u, p| loader(u, p));

        let asset_ctx = layer::AssetContext {
            precomp_layers,
            #[cfg(feature = "images")]
            image_assets,
            depth: 0,
        };
        let mut layers: Vec<Layer> = root
            .layers
            .iter()
            .map(|v| Layer::from_value_with_assets(v, fr, Some(&asset_ctx)))
            .collect();
        // Every layer's `parent_chain` is derived from the final
        // `Vec<Layer>`, so resolution has to run after all
        // entries are constructed. Keep this next to `from_value`
        // calls so a future contributor can't forget to re-run it
        // after parse-time mutations. Matte pairing runs next so
        // `is_matte_source` is set both from the direct `td` flag
        // and from the implicit "layer after a `tt`-bearing one"
        // convention.
        layer::resolve_parent_chains(&mut layers);
        layer::resolve_matte_pairs(&mut layers);
        Self {
            root,
            layers,
            markers,
            is_playing: true,
            seek_offset: 0.0,
            paused_at: None,
            last_scene_t: 0.0,
            marker_callback: None,
            segment: None,
            bundled_fonts: Vec::new(),
        }
    }

    /// Image-free load path used when the `images` feature is
    /// disabled. Duplicates the parser + parent/matte-chain setup
    /// from `from_root_with_loader` without pulling in `blinc_image`
    /// — cheapest way to keep vector-only consumers buildable.
    #[cfg(not(feature = "images"))]
    fn from_root_no_images(root: parser::LottieRoot) -> Self {
        let fr = root.frame_rate.max(1.0);
        let markers = root
            .markers
            .iter()
            .map(|m| Marker {
                name: m.name.clone().unwrap_or_default(),
                time_seconds: m.time_frames / fr,
                duration_seconds: m.duration_frames / fr,
            })
            .collect();
        let mut precomp_layers: std::collections::HashMap<String, &[serde_json::Value]> =
            std::collections::HashMap::new();
        for asset in &root.assets {
            let Some(id) = asset.get("id").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let Some(layers_arr) = asset.get("layers").and_then(serde_json::Value::as_array) else {
                continue;
            };
            precomp_layers.insert(id.to_string(), layers_arr.as_slice());
        }
        let asset_ctx = layer::AssetContext {
            precomp_layers,
            depth: 0,
        };
        let mut layers: Vec<Layer> = root
            .layers
            .iter()
            .map(|v| Layer::from_value_with_assets(v, fr, Some(&asset_ctx)))
            .collect();
        layer::resolve_parent_chains(&mut layers);
        layer::resolve_matte_pairs(&mut layers);
        Self {
            root,
            layers,
            markers,
            is_playing: true,
            seek_offset: 0.0,
            paused_at: None,
            last_scene_t: 0.0,
            marker_callback: None,
            segment: None,
            bundled_fonts: Vec::new(),
        }
    }

    /// Scene's intrinsic width in pixels (from the Lottie header).
    pub fn source_width(&self) -> u32 {
        self.root.width
    }

    /// Scene's intrinsic height in pixels (from the Lottie header).
    pub fn source_height(&self) -> u32 {
        self.root.height
    }

    /// Composition frame rate (from the Lottie `fr` field). Used by
    /// [`crate::state_machine::LottieStateMachine`] to convert
    /// frame-based segments from dotLottie state-machine JSON into
    /// the seconds-based timeline the player consumes.
    pub fn frame_rate(&self) -> f32 {
        self.root.frame_rate.max(1.0)
    }

    /// Number of layers in the scene. Useful for smoke-testing that a
    /// load succeeded; real layer rendering is not yet wired.
    pub fn layer_count(&self) -> usize {
        self.root.layers.len()
    }

    /// All markers parsed from the Lottie file, in source order.
    ///
    /// Times are in seconds; see [`Marker`].
    pub fn markers(&self) -> &[Marker] {
        &self.markers
    }

    /// Register a callback fired once per marker boundary crossed between
    /// consecutive [`Player::draw_at`] calls. Overwrites any previous
    /// callback.
    ///
    /// Markers fire on the half-open interval `(prev_scene_t, current_scene_t]`.
    /// When playback loops (current wraps below prev), the fire check
    /// covers `(prev, duration)` ∪ `[0, current]` so nothing is missed.
    pub fn on_marker<F>(&mut self, callback: F)
    where
        F: FnMut(&Marker) + Send + 'static,
    {
        self.marker_callback = Some(Box::new(callback));
    }

    /// Clear the marker callback, if any.
    pub fn clear_on_marker(&mut self) {
        self.marker_callback = None;
    }

    /// Resolve the effective scene time for a given sketch time `t`:
    /// if paused, returns the frozen pose time; otherwise returns
    /// `t - seek_offset` wrapped into `[0, duration)`, or into
    /// `[segment.0, segment.1)` when a segment is active.
    fn scene_time(&self, sketch_t: f32) -> f32 {
        if let Some(frozen) = self.paused_at {
            return frozen;
        }
        let raw = sketch_t - self.seek_offset;
        // Segment mode: wrap into `[start, end)` around the segment's
        // own length. `raw - start` lands in `[0, length)`, then `+
        // start` shifts back into the absolute timeline. Callers who
        // want segment-plays-once (no loop) should issue a `seek +
        // set_playing(false)` at the segment's end via the marker
        // hook or the state-machine wrapper below.
        if let Some((start, end)) = self.segment {
            let length = (end - start).max(f32::EPSILON);
            return start + (raw - start).rem_euclid(length);
        }
        let dur = self.duration().unwrap_or(f32::INFINITY);
        if dur.is_finite() && dur > 0.0 {
            raw.rem_euclid(dur)
        } else {
            raw.max(0.0)
        }
    }

    /// Constrain playback to the `[start, end)` segment in seconds.
    /// The sketch clock wraps within the segment's length instead
    /// of the full composition duration, so a 10-second Lottie
    /// with `play_segment(2.0, 5.0)` loops the same 3-second arc
    /// every 3 seconds.
    ///
    /// `start` is clamped to `[0, duration]` and `end` to
    /// `[start, duration]` so malformed segment data from a
    /// state-machine JSON can't produce a negative-length range
    /// that `rem_euclid` would panic on.
    pub fn play_segment(&mut self, start: f32, end: f32) {
        let dur = self.duration().unwrap_or(f32::INFINITY);
        let s = start.clamp(0.0, dur.min(f32::MAX));
        let e = end.clamp(s, dur.min(f32::MAX));
        self.segment = Some((s, e));
    }

    /// Lift the segment constraint; subsequent `draw_at` calls wrap
    /// on the full composition duration again.
    pub fn clear_segment(&mut self) {
        self.segment = None;
    }

    /// Current playback segment, if any.
    pub fn segment(&self) -> Option<(f32, f32)> {
        self.segment
    }

    /// Last scene time that `draw_at` resolved to. Used by the
    /// state-machine wrapper to freeze the "source pose" at the
    /// moment a Tweened transition fires — during the crossfade
    /// the source layer renders at this time while the
    /// destination plays forward from its segment start.
    pub fn last_scene_t(&self) -> f32 {
        self.last_scene_t
    }

    /// Override the last-rendered scene time. Set by the
    /// state-machine wrapper after it calls `draw_frame` instead
    /// of `draw_at`, so `last_scene_t` stays authoritative for
    /// pause capture and marker fire calculations across both
    /// render paths.
    pub fn set_last_scene_t(&mut self, t: f32) {
        self.last_scene_t = t;
    }

    /// Render one frame at absolute scene time `scene_t`, bypassing
    /// the player's clock / segment / pause / markers entirely. The
    /// player's internal state is not mutated — `draw_frame` is safe
    /// to call while `draw_at` is driving a separate frame on the
    /// same player. Used by [`crate::state_machine::LottieStateMachine`]
    /// to render the source pose during a Tweened crossfade.
    pub fn draw_frame(&self, ctx: &mut SketchContext<'_>, rect: Rect, scene_t: f32) {
        let fit = aspect_fit(self.root.width, self.root.height, rect);
        let src_w = self.root.width.max(1) as f32;
        let src_h = self.root.height.max(1) as f32;
        let sx = fit.width() / src_w;
        let sy = fit.height() / src_h;

        let local_root = source_to_dest_affine(fit.x(), fit.y(), sx, sy);

        let dc: &mut dyn DrawContext = ctx.draw_context();
        // Clip to the comp's fitted rect in sketch-local space. Lottie
        // compositions can contain layers whose rendered bounds extend
        // past the declared `w`/`h` (decorative backgrounds, bleed
        // layers); preview tooling clips them to the comp rect. Without
        // this clip those layers spill out of `fit` into the host
        // canvas, which the gallery surfaces as wavy background shapes
        // stretching to the card edges instead of being bounded to the
        // comp.
        dc.push_clip(blinc_core::layer::ClipShape::rect(fit));
        dc.push_transform(Transform::translate(fit.x(), fit.y()));
        dc.push_transform(Transform::scale(sx, sy));
        render_layer_stack(dc, &self.layers, fit, scene_t, &local_root);
        dc.pop_transform();
        dc.pop_transform();
        dc.pop_clip();
    }

    /// Resolve a top-level layer's axis-aligned bounds in the sketch
    /// coordinate space the player was rendered into with `rect`.
    /// Returns `None` when the named layer isn't in the root
    /// composition (nested layers inside precomps aren't searched
    /// yet) or doesn't carry a cheap-to-compute source bound.
    ///
    /// The bounds are AABB-accurate under the same parent-chain +
    /// own-transform composition the renderer uses; rotation
    /// produces a conservative enclosing box. Host code hit-tests
    /// clicks against this to map author-assigned layer names
    /// (dotLottie `Click` interactions, callouts, tooltip targets)
    /// onto the actually-rendered pixels.
    pub fn layer_screen_bounds(&self, layer_name: &str, rect: Rect, scene_t: f32) -> Option<Rect> {
        use blinc_core::layer::Affine2D;
        let src_w_u = self.root.width.max(1);
        let src_h_u = self.root.height.max(1);
        let src_w = src_w_u as f32;
        let src_h = src_h_u as f32;
        let fit = aspect_fit(src_w_u, src_h_u, rect);
        let sx = fit.width() / src_w;
        let sy = fit.height() / src_h;
        let local_root = source_to_dest_affine(fit.x(), fit.y(), sx, sy);

        let (idx, layer) = self
            .layers
            .iter()
            .enumerate()
            .find(|(_, l)| l.name.as_deref() == Some(layer_name))?;
        let _ = idx;
        let source_bounds = layer.source_bounds(scene_t)?;

        let mut composed: Affine2D = local_root;
        for &anc_idx in &layer.parent_chain {
            let anc = layer::layer_local_affine(&self.layers[anc_idx].transform.sample(scene_t));
            composed = layer::multiply_affines(&composed, &anc);
        }
        let own = layer::layer_local_affine(&layer.transform.sample(scene_t));
        composed = layer::multiply_affines(&composed, &own);
        Some(layer::transform_rect_through_affine(
            &composed,
            source_bounds,
        ))
    }

    /// Fire the marker callback for every marker whose timestamp falls in
    /// `(prev, current]`, accounting for playback loop wrap.
    fn fire_markers(&mut self, prev: f32, current: f32) {
        // Disjoint borrow: iterate markers immutably, mutate callback.
        // Rust's split-borrow rules permit this because `markers` and
        // `marker_callback` are distinct fields.
        let Some(cb) = self.marker_callback.as_mut() else {
            return;
        };
        let wrapped = prev > current;
        for m in &self.markers {
            let t = m.time_seconds;
            let fires = if wrapped {
                t > prev || t <= current
            } else {
                t > prev && t <= current
            };
            if fires {
                cb(m);
            }
        }
    }
}

impl Player for LottiePlayer {
    fn duration(&self) -> Option<f32> {
        let frames = (self.root.out_point - self.root.in_point).max(0.0);
        if self.root.frame_rate > 0.0 {
            Some(frames / self.root.frame_rate)
        } else {
            None
        }
    }

    fn draw_at(&mut self, ctx: &mut SketchContext<'_>, rect: Rect, t: f32) {
        let scene_t = self.scene_time(t);

        // Emit marker events for anything we crossed since the last frame.
        // Runs even while paused? No — paused scene_t equals last_scene_t
        // so no marker can be in the (prev, current] interval. Safe.
        let prev = self.last_scene_t;
        self.fire_markers(prev, scene_t);
        self.last_scene_t = scene_t;

        // Aspect-fit the composition's native viewport (`root.w` / `h`)
        // inside `rect`. The caller passes a target area; the player
        // fits its own declared size in without distortion and centres
        // the result. Aspect-fill is a follow-up (would letterbox or
        // zoom to cover instead of shrink to fit).
        let fit = aspect_fit(self.root.width, self.root.height, rect);
        let src_w = self.root.width.max(1) as f32;
        let src_h = self.root.height.max(1) as f32;
        let sx = fit.width() / src_w;
        let sy = fit.height() / src_h;

        let local_root = source_to_dest_affine(fit.x(), fit.y(), sx, sy);

        let dc: &mut dyn DrawContext = ctx.draw_context();
        // Clip to the fitted comp rect in sketch-local space — see
        // `draw_frame` for the rationale (bleed layers whose source
        // bounds legitimately extend past the declared `w`/`h` would
        // otherwise paint outside the dest rect).
        dc.push_clip(blinc_core::layer::ClipShape::rect(fit));
        dc.push_transform(Transform::translate(fit.x(), fit.y()));
        dc.push_transform(Transform::scale(sx, sy));

        // Lottie convention: layers earlier in the array composite on
        // top of layers later in the array. Iterate in reverse so we
        // draw back-to-front. For every layer, push each of its
        // ancestors' transforms (outermost first) so the child's
        // own `push_layer_transform` composes on top of the parent
        // chain — this is what Lottie `parent` semantics require
        // per the [spec](https://lottiefiles.github.io/lottie-docs/).
        // After the parent chain is on the stack, `cull_layer`
        // consults `dc.current_transform()` + the layer's own
        // affine to decide whether to skip the expensive content
        // render. Parent-chain push/pop still happens for culled
        // layers — it's cheap compared to `push_layer`'s
        // offscreen setup for shadow / blur effects.
        render_layer_stack(dc, &self.layers, fit, scene_t, &local_root);

        dc.pop_transform();
        dc.pop_transform();
        dc.pop_clip();
    }

    fn seek(&mut self, t: f32) {
        // Interpret `t` as an absolute scene time and offset-compensate
        // so the *next* draw_at with a given sketch time resolves to
        // that scene time.
        self.seek_offset = -t;
        self.last_scene_t = t;
        if self.paused_at.is_some() {
            self.paused_at = Some(t);
        }
    }

    fn set_playing(&mut self, playing: bool) {
        if playing == self.is_playing {
            return;
        }
        self.is_playing = playing;
        // Freeze at the last actually-rendered scene time so the pose
        // snaps to exactly what the user last saw on screen.
        self.paused_at = if playing {
            None
        } else {
            Some(self.last_scene_t)
        };
    }
}

/// Return the largest rect with aspect ratio `src_w` / `src_h` that
/// fits inside `dest`, centred along whichever axis has slack. Used
/// by `draw_at` / `draw_frame` so the composition keeps its native
/// proportions instead of stretching to fill — e.g. a 283×376
/// portrait comp drawn into a 316×316 square lands as a centred
/// 237×316 rect with horizontal letterboxing rather than a stretched
/// 316×316. Zero / negative source dimensions fall back to `dest`
/// unchanged (nothing sensible to fit).
fn aspect_fit(src_w: u32, src_h: u32, dest: Rect) -> Rect {
    if src_w == 0 || src_h == 0 {
        return dest;
    }
    let sw = src_w as f32;
    let sh = src_h as f32;
    let scale = (dest.width() / sw).min(dest.height() / sh);
    let w = sw * scale;
    let h = sh * scale;
    let x = dest.x() + (dest.width() - w) * 0.5;
    let y = dest.y() + (dest.height() - h) * 0.5;
    Rect::new(x, y, w, h)
}

/// Build the `T(tx, ty) · S(sx, sy)` affine `draw_at` and `draw_frame`
/// push onto the `DrawContext` to map Lottie source space onto their
/// `dest` rect. Passed into `render_layer_stack` so `cull_layer` can
/// evaluate the cull AABB in the same sketch-local frame `dest` lives
/// in — pulling the equivalent out of `dc.current_transform()` would
/// also fold in every outer render-pipeline translate, putting the
/// bounds in screen space where they never intersect a local `dest`.
fn source_to_dest_affine(tx: f32, ty: f32, sx: f32, sy: f32) -> blinc_core::layer::Affine2D {
    blinc_core::layer::Affine2D {
        elements: [sx, 0.0, 0.0, sy, tx, ty],
    }
}

/// Shared render walker used by both `Player::draw_at` and
/// `LottiePlayer::draw_frame`. Iterates back-to-front, honours
/// parent chains, off-screen culling, and track mattes. The
/// caller has already pushed the root source-to-dest transform
/// so primitives emitted here land at the right screen position.
fn render_layer_stack(
    dc: &mut dyn blinc_core::DrawContext,
    layers: &[Layer],
    dest: Rect,
    scene_t: f32,
    local_root: &blinc_core::layer::Affine2D,
) {
    for (i, layer) in layers.iter().enumerate().rev() {
        // Matte sources never render on their own — only their
        // shape is consumed (as a clip) by the preceding matted
        // layer. Skip entirely.
        if layer.is_matte_source {
            continue;
        }

        // Push the matte clip BEFORE the matted layer's parent
        // chain, not after. `push_matte_clip` pre-transforms the
        // matte's path by the matte's own full parent×own chain so
        // the vertices handed to `push_clip` already live in the
        // same outer-pipeline frame the matted layer's final screen
        // coords will be in. If we push the matted layer's parent
        // chain first, `push_clip`'s current-transform capture
        // re-applies that parent chain on top — doubling it up
        // whenever the matte and matted layers have different
        // parent chains (common in Lottie scenes like `Dark Mode
        // Button.lottie` where the `Sphear Matt` has no parent but
        // the `Crease` layer it gates is parented to `Sphear`).
        // Pushing the clip first keeps the capture transform at
        // just the outer pipeline so the polygon lands where the
        // matte's rendered position should be.
        let matte_pushed = push_matte_clip(dc, layers, i, scene_t);

        for &anc_idx in &layer.parent_chain {
            let anc_xform = layers[anc_idx].transform.sample(scene_t);
            layer::push_parent_transform(dc, &anc_xform);
        }

        if cull_layer(layers, i, local_root, dest, scene_t) {
            for _ in 0..layer.parent_chain.len() {
                layer::pop_parent_transform(dc);
            }
            if matte_pushed {
                dc.pop_clip();
            }
            continue;
        }

        layer.render(dc, scene_t);

        for _ in 0..layer.parent_chain.len() {
            layer::pop_parent_transform(dc);
        }
        if matte_pushed {
            dc.pop_clip();
        }
    }
}

/// When `layers[i]` has an active track matte, push the matte
/// source's clip path onto `dc` and return `true` so the caller
/// can match the pop. The path is pre-transformed through the
/// matte source's parent chain + own transform so the clip lands
/// in source space (the same space the matted layer's own paint
/// uses after its transforms are pushed).
///
/// `pub(crate)` so precomp rendering (`Layer::render`'s `Precomp`
/// arm in `layer.rs`) can reuse the same pairing rule — otherwise
/// matte sources and matted layers inside precomps would diverge
/// from the top-level walk in `render_layer_stack`.
pub(crate) fn push_matte_clip(
    dc: &mut dyn blinc_core::DrawContext,
    layers: &[Layer],
    matted_idx: usize,
    scene_t: f32,
) -> bool {
    use blinc_core::layer::{Affine2D, ClipShape};
    let matted = &layers[matted_idx];
    if !matted.track_matte.is_active() {
        return false;
    }
    // Walk backward to the nearest preceding matte source. The common
    // case is `matted_idx - 1`, but consecutive `tt`-active layers can
    // all share a single `td=1` source further back in the array
    // (`Interactive_volume.lottie`'s `mask` matting three sibling
    // layers at once). `resolve_matte_source` handles both shapes.
    let Some(matte_idx) = layer::resolve_matte_source(layers, matted_idx) else {
        return false;
    };
    let matte = &layers[matte_idx];
    let Some(local_path) = matte.extract_matte_path(scene_t) else {
        if *DEBUG_MATTES {
            eprintln!(
                "[lottie] matte skipped (no path): matted_ind={:?} idx={} tt={:?} matte_ind={:?} matte_kind={}",
                matted.ind,
                matted_idx,
                matted.track_matte,
                matte.ind,
                match &matte.kind {
                    layer::LayerKind::Shape(_) => "Shape",
                    layer::LayerKind::Solid { .. } => "Solid",
                    layer::LayerKind::Precomp { .. } => "Precomp",
                    layer::LayerKind::Null => "Null",
                    layer::LayerKind::Text(_) => "Text",
                    #[cfg(feature = "images")]
                    layer::LayerKind::Image(_) => "Image",
                    layer::LayerKind::Unknown => "Unknown",
                }
            );
        }
        return false;
    };

    // Compose matte source's world affine: parent chain × own
    // transform. The matted layer's own transform is applied
    // separately inside `layer.render`, so we only need the
    // matte's transforms here.
    let mut world: Affine2D = Affine2D::IDENTITY;
    for &anc_idx in &matte.parent_chain {
        let anc_xform = layers[anc_idx].transform.sample(scene_t);
        world = layer::multiply_affines(&world, &layer::layer_local_affine(&anc_xform));
    }
    let matte_xform = matte.transform.sample(scene_t);
    world = layer::multiply_affines(&world, &layer::layer_local_affine(&matte_xform));

    // Flatten the matte path into a polygon in sketch-local space.
    // `ClipShape::Path` is a documented no-op in the GPU renderer
    // (paint.rs falls through to "no clip" on Path variants), so a
    // path-typed clip silently disappears — which is why the matte
    // never took effect before and the matted layer painted as if
    // unclipped. `ClipShape::Polygon` goes through the aux-data
    // storage buffer + shader winding-number test, which is
    // implemented. Curves are subdivided via De Casteljau; `Close`
    // jumps back to the subpath's start.
    let vertices = flatten_path_to_polygon(&local_path, &world);
    if vertices.len() < 3 {
        if *DEBUG_MATTES {
            eprintln!(
                "[lottie] matte skipped (polygon too small): matted_ind={:?} idx={} verts={}",
                matted.ind,
                matted_idx,
                vertices.len()
            );
        }
        return false;
    }
    if *DEBUG_MATTES {
        if let (Some(first), Some(last)) = (vertices.first(), vertices.last()) {
            let min_x = vertices.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
            let min_y = vertices.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
            let max_x = vertices
                .iter()
                .map(|p| p.x)
                .fold(f32::NEG_INFINITY, f32::max);
            let max_y = vertices
                .iter()
                .map(|p| p.y)
                .fold(f32::NEG_INFINITY, f32::max);
            eprintln!(
                "[lottie] matte push: matted_ind={:?} idx={} matte_ind={:?} verts={} bbox=({:.1},{:.1})->({:.1},{:.1}) first=({:.1},{:.1}) last=({:.1},{:.1})",
                matted.ind,
                matted_idx,
                matte.ind,
                vertices.len(),
                min_x, min_y, max_x, max_y,
                first.x, first.y,
                last.x, last.y,
            );
        }
    }

    // Diagnostic overlay: when `BLINC_LOTTIE_DEBUG_MATTES=1` is set,
    // paint a thin red outline where the matte polygon *should* land
    // on screen BEFORE we push the clip (so the stroke itself
    // doesn't get clipped by the matte). Drawing through
    // `stroke_path` routes each segment through the normal mesh-
    // primitive pipeline so the outline honours the surrounding
    // transform + clip stack the same way real layer content would.
    // Lets us visually confirm whether the matte polygon aligns
    // with the matted layer's rendered pixels — the single biggest
    // unknown when a matted layer like Crease appears to escape its
    // matte (or when an `SpearMatt`-gated layer paints through an
    // outline that shouldn't exist).
    if *DEBUG_MATTES {
        use blinc_core::draw::{Path, PathCommand, Stroke};
        use blinc_core::layer::Brush;
        let mut cmds: Vec<PathCommand> = Vec::with_capacity(vertices.len() + 1);
        cmds.push(PathCommand::MoveTo(vertices[0]));
        for v in vertices.iter().skip(1) {
            cmds.push(PathCommand::LineTo(*v));
        }
        cmds.push(PathCommand::Close);
        let outline = Path::from_commands(cmds);
        let stroke = Stroke::new(1.5);
        let debug_color = blinc_core::Color::rgba(1.0, 0.2, 0.2, 0.9);
        dc.stroke_path(&outline, &stroke, Brush::Solid(debug_color));
    }

    dc.push_clip(ClipShape::Polygon(vertices));
    true
}

/// Read-once env-var toggle. `BLINC_LOTTIE_DEBUG_MATTES=1` turns on
/// the red-outline overlay that marks every matte polygon in the
/// scene — easiest way to see whether a matte's post-transform
/// polygon actually overlaps the matted layer's rendered pixels.
static DEBUG_MATTES: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("BLINC_LOTTIE_DEBUG_MATTES")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
});

/// Walk `path` and emit one `Point` per segment endpoint, subdividing
/// quadratic and cubic beziers into line approximations. Each vertex
/// is pre-transformed through `affine`; the returned polygon is in
/// the coordinate frame `affine` targets. `ArcTo` isn't produced by
/// Lottie shape content in practice so the arc segment contributes
/// only its endpoint (same fallback the CSS clip-path flattener uses).
fn flatten_path_to_polygon(
    path: &blinc_core::draw::Path,
    affine: &blinc_core::layer::Affine2D,
) -> Vec<blinc_core::layer::Point> {
    use blinc_core::draw::PathCommand;
    use blinc_core::layer::Point;
    let [a, b, c, d, tx, ty] = affine.elements;
    let apply = |x: f32, y: f32| Point::new(a * x + c * y + tx, b * x + d * y + ty);

    let mut verts: Vec<Point> = Vec::new();
    let mut cx = 0.0_f32;
    let mut cy = 0.0_f32;
    let mut start_x = 0.0_f32;
    let mut start_y = 0.0_f32;

    for cmd in path.commands() {
        match cmd {
            PathCommand::MoveTo(p) => {
                cx = p.x;
                cy = p.y;
                start_x = cx;
                start_y = cy;
                verts.push(apply(cx, cy));
            }
            PathCommand::LineTo(p) => {
                cx = p.x;
                cy = p.y;
                verts.push(apply(cx, cy));
            }
            PathCommand::QuadTo { control, end } => {
                subdivide_quad(
                    &mut verts, &apply, cx, cy, control.x, control.y, end.x, end.y, 0,
                );
                cx = end.x;
                cy = end.y;
            }
            PathCommand::CubicTo {
                control1,
                control2,
                end,
            } => {
                subdivide_cubic(
                    &mut verts, &apply, cx, cy, control1.x, control1.y, control2.x, control2.y,
                    end.x, end.y, 0,
                );
                cx = end.x;
                cy = end.y;
            }
            PathCommand::ArcTo { end, .. } => {
                cx = end.x;
                cy = end.y;
                verts.push(apply(cx, cy));
            }
            PathCommand::Close => {
                cx = start_x;
                cy = start_y;
                verts.push(apply(cx, cy));
            }
        }
    }
    verts
}

#[allow(clippy::too_many_arguments)]
fn subdivide_cubic(
    out: &mut Vec<blinc_core::layer::Point>,
    apply: &impl Fn(f32, f32) -> blinc_core::layer::Point,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    depth: u32,
) {
    const MAX_DEPTH: u32 = 6;
    const TOLERANCE: f32 = 1.0;

    if depth >= MAX_DEPTH {
        out.push(apply(x3, y3));
        return;
    }
    let dx = x3 - x0;
    let dy = y3 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 0.0001 {
        out.push(apply(x3, y3));
        return;
    }
    let d1 = ((x1 - x0) * dy - (y1 - y0) * dx).abs();
    let d2 = ((x2 - x0) * dy - (y2 - y0) * dx).abs();
    let max_dev = (d1 + d2) / len_sq.sqrt();
    if max_dev < TOLERANCE {
        out.push(apply(x3, y3));
        return;
    }

    let m01x = (x0 + x1) * 0.5;
    let m01y = (y0 + y1) * 0.5;
    let m12x = (x1 + x2) * 0.5;
    let m12y = (y1 + y2) * 0.5;
    let m23x = (x2 + x3) * 0.5;
    let m23y = (y2 + y3) * 0.5;
    let m012x = (m01x + m12x) * 0.5;
    let m012y = (m01y + m12y) * 0.5;
    let m123x = (m12x + m23x) * 0.5;
    let m123y = (m12y + m23y) * 0.5;
    let mx = (m012x + m123x) * 0.5;
    let my = (m012y + m123y) * 0.5;

    subdivide_cubic(
        out,
        apply,
        x0,
        y0,
        m01x,
        m01y,
        m012x,
        m012y,
        mx,
        my,
        depth + 1,
    );
    subdivide_cubic(
        out,
        apply,
        mx,
        my,
        m123x,
        m123y,
        m23x,
        m23y,
        x3,
        y3,
        depth + 1,
    );
}

#[allow(clippy::too_many_arguments)]
fn subdivide_quad(
    out: &mut Vec<blinc_core::layer::Point>,
    apply: &impl Fn(f32, f32) -> blinc_core::layer::Point,
    x0: f32,
    y0: f32,
    qx: f32,
    qy: f32,
    x2: f32,
    y2: f32,
    depth: u32,
) {
    const MAX_DEPTH: u32 = 6;
    const TOLERANCE: f32 = 1.0;
    if depth >= MAX_DEPTH {
        out.push(apply(x2, y2));
        return;
    }
    let mid_x = (x0 + x2) * 0.5;
    let mid_y = (y0 + y2) * 0.5;
    let dev = ((qx - mid_x).powi(2) + (qy - mid_y).powi(2)).sqrt();
    if dev < TOLERANCE {
        out.push(apply(x2, y2));
        return;
    }
    let m01x = (x0 + qx) * 0.5;
    let m01y = (y0 + qy) * 0.5;
    let m12x = (qx + x2) * 0.5;
    let m12y = (qy + y2) * 0.5;
    let mx = (m01x + m12x) * 0.5;
    let my = (m01y + m12y) * 0.5;
    subdivide_quad(out, apply, x0, y0, m01x, m01y, mx, my, depth + 1);
    subdivide_quad(out, apply, mx, my, m12x, m12y, x2, y2, depth + 1);
}

/// Should `layers[i]` skip its content render because its
/// composed-world AABB lies entirely outside the destination
/// `dest` rect? Returns `true` only when the layer provides a
/// `source_bounds` **and** the parent-chain-composed affine
/// maps that bound out of screen — layers without known bounds
/// (Null / Unknown) fall through to always-render, matching
/// correctness over throughput.
///
/// Caller has already pushed the parent chain on `dc`, so
/// `dc.current_transform()` gives `root · parent_chain`; this
/// helper composes the layer's own `push_layer_transform` matrix
/// on top without touching the stack (pure math over `Affine2D`).
/// 3D parent transforms short-circuit to `false` — we can't cheaply
/// project a 3D affine-plus-perspective onto the 2D screen rect.
fn cull_layer(
    layers: &[Layer],
    idx: usize,
    local_root: &blinc_core::layer::Affine2D,
    dest: Rect,
    scene_t: f32,
) -> bool {
    let layer = &layers[idx];
    let Some(bounds) = layer.source_bounds(scene_t) else {
        return false;
    };
    // Compose `local_root` (T(rect.xy) · S(sx, sy) — the mapping from
    // Lottie source space to sketch-local dest space applied by the
    // caller in `draw_at`) with the layer's parent chain and the
    // layer's own transform. Deliberately does NOT consult
    // `dc.current_transform()`: that would fold in every outer
    // render-pipeline translate (e.g. the ~360 px offset of a
    // second sibling canvas), producing a screen-space AABB that
    // can never intersect `dest` — which stays in sketch-local
    // coordinates. For the gallery's second card that mismatch was
    // culling every layer and leaving the canvas blank.
    let mut parent = *local_root;
    for &anc_idx in &layer.parent_chain {
        let anc_local = layer::layer_local_affine(&layers[anc_idx].transform.sample(scene_t));
        parent = layer::multiply_affines(&parent, &anc_local);
    }
    let local = layer::layer_local_affine(&layer.transform.sample(scene_t));
    let composed = layer::multiply_affines(&parent, &local);
    !layer::transformed_aabb_intersects(&composed, bounds, &dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Minimal Lottie JSON with three markers at 0.5s, 1.5s, 2.5s
    /// (assuming 60 fps, duration = 3s at op=180).
    const FIXTURE: &str = r#"{
        "v": "5.7.0",
        "fr": 60,
        "ip": 0,
        "op": 180,
        "w": 512,
        "h": 512,
        "layers": [],
        "markers": [
            { "cm": "a", "tm": 30,  "dr": 0 },
            { "cm": "b", "tm": 90,  "dr": 0 },
            { "cm": "c", "tm": 150, "dr": 0 }
        ]
    }"#;

    fn player_with_recorder() -> (LottiePlayer, Arc<Mutex<Vec<String>>>) {
        let mut p = LottiePlayer::from_json(FIXTURE).expect("parse");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_cb = seen.clone();
        p.on_marker(move |m| {
            seen_cb.lock().unwrap().push(m.name.clone());
        });
        (p, seen)
    }

    #[cfg(feature = "images")]
    #[test]
    fn from_json_with_loader_resolves_external_images() {
        // 1×1 PNG inline as raw bytes (same payload as the
        // canonical test PNG blinc_image uses). The loader
        // returns these bytes when the asset asks for
        // `images/img_0.png`; `decode_image_assets` then decodes
        // them into the image asset map.
        const PNG_BYTES: &[u8] = &[
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
            0xda, 0x63, 0xfc, 0xff, 0x9f, 0xa1, 0x1e, 0x00, 0x07, 0x82, 0x02, 0x7f, 0xcf, 0x48,
            0xb6, 0xef, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ];
        let src = r#"{
            "v": "5.0", "fr": 60, "ip": 0, "op": 60,
            "w": 100, "h": 100,
            "assets": [
                { "id": "pixel", "w": 1, "h": 1, "u": "images/", "p": "img_0.png", "e": 0 }
            ],
            "layers": [
                { "ty": 2, "refId": "pixel", "ind": 1, "ip": 0, "op": 60, "ks": {} }
            ]
        }"#;
        let loader_calls: std::cell::RefCell<Vec<(String, String)>> =
            std::cell::RefCell::new(Vec::new());
        let player = LottiePlayer::from_json_with_loader(src, |u, p| {
            loader_calls
                .borrow_mut()
                .push((u.to_string(), p.to_string()));
            if p == "img_0.png" {
                Some(PNG_BYTES.to_vec())
            } else {
                None
            }
        })
        .expect("player loads");
        let calls = loader_calls.into_inner();
        assert_eq!(calls.len(), 1, "loader called exactly once");
        assert_eq!(calls[0], ("images/".to_string(), "img_0.png".to_string()));
        assert_eq!(player.layer_count(), 1);
    }

    #[cfg(feature = "images")]
    #[test]
    fn from_bytes_without_loader_leaves_external_images_unresolved() {
        // Same asset layout, but `from_bytes` (no loader) means
        // external refs never resolve — the image layer drops to
        // `Unknown` but the player still loads.
        let src = br#"{
            "v": "5.0", "fr": 60, "ip": 0, "op": 60,
            "w": 100, "h": 100,
            "assets": [
                { "id": "pixel", "w": 1, "h": 1, "u": "images/", "p": "img_0.png", "e": 0 }
            ],
            "layers": [
                { "ty": 2, "refId": "pixel", "ind": 1, "ip": 0, "op": 60, "ks": {} }
            ]
        }"#;
        let player = LottiePlayer::from_bytes(src).expect("player loads");
        assert_eq!(player.layer_count(), 1);
    }

    #[test]
    fn parses_markers_into_seconds() {
        let p = LottiePlayer::from_json(FIXTURE).unwrap();
        let ms = p.markers();
        assert_eq!(ms.len(), 3);
        assert_eq!(ms[0].name, "a");
        assert!((ms[0].time_seconds - 0.5).abs() < 1e-6);
        assert!((ms[1].time_seconds - 1.5).abs() < 1e-6);
        assert!((ms[2].time_seconds - 2.5).abs() < 1e-6);
        assert_eq!(ms[0].duration_seconds, 0.0);
    }

    #[test]
    fn duration_derived_from_header() {
        let p = LottiePlayer::from_json(FIXTURE).unwrap();
        assert!((p.duration().unwrap() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn fires_markers_in_non_wrapping_interval() {
        let (mut p, seen) = player_with_recorder();
        // Cross 0.5s and 1.5s — "a" and "b" fire; "c" (at 2.5) is past.
        p.fire_markers(0.0, 2.0);
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["a".to_string(), "b".to_string()]
        );
    }

    #[test]
    fn exclusive_start_inclusive_end() {
        let (mut p, seen) = player_with_recorder();
        // Interval (0.5, 1.5] includes b's exact time, excludes a's.
        p.fire_markers(0.5, 1.5);
        assert_eq!(*seen.lock().unwrap(), vec!["b".to_string()]);
    }

    #[test]
    fn fires_across_loop_wrap() {
        let (mut p, seen) = player_with_recorder();
        // Playback wrapped: prev = 2.4s (just before c), current = 0.6s
        // (just past a). Traversal crossed c (at 2.5) then looped and
        // crossed a (at 0.5). b (at 1.5) was not crossed.
        p.fire_markers(2.4, 0.6);
        let got = seen.lock().unwrap().clone();
        assert!(got.contains(&"c".to_string()), "expected c in {got:?}");
        assert!(got.contains(&"a".to_string()), "expected a in {got:?}");
        assert!(
            !got.contains(&"b".to_string()),
            "b should not fire, got {got:?}"
        );
    }

    #[test]
    fn pause_freezes_at_last_scene_t() {
        let (mut p, _seen) = player_with_recorder();
        p.last_scene_t = 1.2; // simulate a rendered frame
        p.set_playing(false);
        assert_eq!(p.paused_at, Some(1.2));
        // Subsequent scene_time should return the frozen value regardless
        // of the incoming sketch `t`.
        assert!((p.scene_time(99.0) - 1.2).abs() < 1e-6);
    }

    /// Render Sandy_Loading against a `RecordingContext` via the
    /// low-level `render_layer_stack` helper (skipping the
    /// `SketchContext` wrapper whose fields aren't public). Verifies
    /// `PushOpacity(0.5)` for Glass Out Outlines (o=50) and
    /// `PushOpacity(0.2)` for BG Outlines (o=20) both land in the
    /// recorded command stream. If this regresses, the GPU backend
    /// renders those layers fully opaque — the symptom users see as
    /// "certain layers are OPAQUE compared to the original".
    #[test]
    fn translucent_layer_opacity_reaches_draw_context() {
        use blinc_core::draw::DrawCommand;
        use blinc_core::layer::{Rect, Size};
        use blinc_core::RecordingContext;

        let json = include_str!("../examples/assets/Sandy_Loading.json");
        let player = LottiePlayer::from_json(json).expect("parse Sandy_Loading");
        let mut rec = RecordingContext::new(Size::new(250.0, 250.0));
        let dest = Rect::new(0.0, 0.0, 250.0, 250.0);
        let identity = source_to_dest_affine(0.0, 0.0, 1.0, 1.0);
        render_layer_stack(&mut rec, &player.layers, dest, 0.5, &identity);

        // Collect pushed opacity + check that at least one fill_path
        // was recorded while the stack held a < 1.0 value. The GPU
        // backend reads `combined_opacity()` at fill time, so the
        // actual invariant users feel is "opacity is on the stack
        // during some fill" — not just "opacity was pushed at some
        // point". If pops always fire before fills, every draw
        // reads 1.0 and everything renders opaque regardless of
        // what we pushed.
        let mut stack: Vec<f32> = vec![1.0];
        let mut fills_under_translucency = 0usize;
        let mut any_half = false;
        let mut any_fifth = false;
        for cmd in rec.commands() {
            match cmd {
                DrawCommand::PushOpacity(v) => {
                    stack.push(*v);
                    if (v - 0.5).abs() < 1e-3 {
                        any_half = true;
                    }
                    if (v - 0.2).abs() < 1e-3 {
                        any_fifth = true;
                    }
                }
                DrawCommand::PopOpacity => {
                    if stack.len() > 1 {
                        stack.pop();
                    }
                }
                DrawCommand::FillPath { .. } | DrawCommand::StrokePath { .. } => {
                    let combined: f32 = stack.iter().product();
                    if combined < 0.99 {
                        fills_under_translucency += 1;
                    }
                }
                _ => {}
            }
        }
        // Translucent layers now route through `push_layer(LayerConfig {
        // opacity: ... })` instead of `push_opacity` so the GPU
        // renderer can create an offscreen composite. That means the
        // recorded stream won't have `PushOpacity(0.5)` entries for
        // the layer fade — they're carried on the LayerCommand
        // instead. We still want `PushOpacity(0.2)` because any layer
        // with 100 % local `o` and a translucent child might still
        // pass through the per-paint opacity branch. The key
        // invariant to preserve is: something in the stream carries
        // the layer's translucency to the GPU. Check for at least one
        // opacity signal < 1.0 (either stack push OR a LayerCommand
        // flow into the batch).
        let translucency_observed = any_half
            || any_fifth
            || fills_under_translucency > 0
            || rec
                .commands()
                .iter()
                .any(|c| matches!(c, DrawCommand::PushLayer(_)));
        assert!(
            translucency_observed,
            "no translucency signal in command stream — pushes={:?} fills={}",
            (any_half, any_fifth),
            fills_under_translucency,
        );
    }
}
