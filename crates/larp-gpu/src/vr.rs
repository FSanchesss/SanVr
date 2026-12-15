//! VR mode (`LARP_VR=1`): the title's frames shown in an OpenXR headset
//! (Meta Quest through Quest Link / Air Link / Steam Link, or any PC
//! headset), with the head steering the title's camera.
//!
//! How it fits together:
//! - The title's camera thread publishes each frame's camera
//!   (`apps/larp` `first_person_fov.rs`, the publish hook). [`publish`]
//!   turns that camera by the head's rotation (relative to where the
//!   player looked when VR started or was recentred), moves it with the
//!   head and, in stereo, to the left or right eye in turn: alternate eye
//!   rendering, one eye per title frame. The frame's field of view gets
//!   a tag in its lowest four mantissa bits, so that the frame can be
//!   recognised later.
//! - When the frame's upscaler runs ([`dispatched`], render thread), the
//!   tag says which published camera, eye and head pose it was drawn with.
//! - At the title's present ([`present`]), the picture is drawn into that
//!   eye's OpenXR swap chain image and the HUD planes into a HUD image.
//! - A thread of ours runs the OpenXR frame loop at the headset's rate. It
//!   submits each eye's latest picture with the pose it was drawn with,
//!   so the runtime reprojects it to where the head is now. The HUD is a
//!   quad in front of the face.
//!
//! The OpenXR runtime is loaded directly (the active runtime's manifest in
//! the registry, `XR_RUNTIME_JSON` to override): no loader DLL ships.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use openxr as xr;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

fn env_on(key: &str, default: bool) -> bool {
    match std::env::var(key) {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"),
        Err(_) => default,
    }
}

fn env_f32(key: &str, default: f32, range: std::ops::RangeInclusive<f32>) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().replace(',', ".").parse::<f32>().ok())
        .filter(|v| range.contains(v))
        .unwrap_or(default)
}

/// VR mode is on (`LARP_VR`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("LARP_VR", false))
}

struct Options {
    /// Two eyes in turn (`LARP_VR_MODE=stereo`, default) or one picture
    /// for both (`mono`): no depth, but every frame reaches both eyes.
    stereo: bool,
    /// The horizon stays level (`LARP_VR_HORIZON=level`, default): the
    /// title's pitch and roll are left out and the head alone looks up and
    /// down. `game` keeps them (the stick tilts the world).
    level: bool,
    /// The head's movement moves the camera (`LARP_VR_LEAN`, default on).
    lean: bool,
    /// Metres of the title's world per metre of the player's (`LARP_VR_SCALE`).
    scale: f32,
    /// The HUD quad: distance and width in metres (`LARP_VR_HUD_DISTANCE`,
    /// `LARP_VR_HUD_WIDTH`).
    hud_distance: f32,
    hud_width: f32,
    /// The head turns the camera at all (`LARP_VR_HEAD`, default on); off,
    /// the picture is a fixed screen in front of the player.
    head: bool,
    /// The head steers the title's own camera (`LARP_VR_STEER`, default
    /// on): its turns go into the title's look input as a stick's would,
    /// so walking, driving and aiming follow where the player looks.
    /// Off, the head only turns the picture on top of the title's camera.
    steer: bool,
    /// The title's field of view is the headset's (`LARP_VR_FILL`, default
    /// on): the picture fills the view instead of sitting in it like a
    /// screen. Zooms keep their ratio.
    fill: bool,
    /// Ducking this many metres below the standing height (at the last
    /// recentre) crouches the character, by a tap of the left stick
    /// (`LARP_VR_CROUCH`; 0 turns it off).
    crouch: f32,
}

fn options() -> &'static Options {
    static OPTIONS: OnceLock<Options> = OnceLock::new();
    OPTIONS.get_or_init(|| Options {
        stereo: !matches!(std::env::var("LARP_VR_MODE").as_deref().map(str::trim), Ok("mono" | "MONO" | "Mono")),
        level: !matches!(std::env::var("LARP_VR_HORIZON").as_deref().map(str::trim), Ok("game" | "GAME" | "Game")),
        lean: env_on("LARP_VR_LEAN", true),
        scale: env_f32("LARP_VR_SCALE", 1.0, 0.1..=10.0),
        hud_distance: env_f32("LARP_VR_HUD_DISTANCE", 1.25, 0.3..=10.0),
        hud_width: env_f32("LARP_VR_HUD_WIDTH", 1.35, 0.2..=10.0),
        head: env_on("LARP_VR_HEAD", true),
        steer: env_on("LARP_VR_STEER", true),
        fill: env_on("LARP_VR_FILL", true),
        crouch: env_f32("LARP_VR_CROUCH", 0.35, 0.0..=1.5),
    })
}

// ---------------------------------------------------------------------------
// Small vector maths
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct V3 {
    x: f32,
    y: f32,
    z: f32,
}

impl V3 {
    const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    fn norm(self) -> Option<Self> {
        let l = self.len();
        (l > 1e-6 && l.is_finite()).then(|| self.mul(1.0 / l))
    }
    fn finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
    fn from_xr(v: xr::Vector3f) -> Self {
        Self::new(v.x, v.y, v.z)
    }
    fn to_xr(self) -> xr::Vector3f {
        xr::Vector3f { x: self.x, y: self.y, z: self.z }
    }
}

/// A unit quaternion (w, x, y, z).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Q {
    w: f32,
    x: f32,
    y: f32,
    z: f32,
}

impl Q {
    const IDENTITY: Self = Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 };
    fn mul(self, o: Self) -> Self {
        Self {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }
    fn conj(self) -> Self {
        Self { w: self.w, x: -self.x, y: -self.y, z: -self.z }
    }
    fn normalized(self) -> Option<Self> {
        let l = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        (l > 1e-6 && l.is_finite()).then(|| Self { w: self.w / l, x: self.x / l, y: self.y / l, z: self.z / l })
    }
    fn rotate(self, v: V3) -> V3 {
        let u = V3::new(self.x, self.y, self.z);
        let t = u.cross(v).mul(2.0);
        v.add(t.mul(self.w)).add(u.cross(t))
    }
    /// About the y axis (OpenXR's up) by `angle` radians.
    fn yaw(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self { w: c, x: 0.0, y: s, z: 0.0 }
    }
    fn from_xr(q: xr::Quaternionf) -> Self {
        Self { w: q.w, x: q.x, y: q.y, z: q.z }
    }
    fn to_xr(self) -> xr::Quaternionf {
        xr::Quaternionf { x: self.x, y: self.y, z: self.z, w: self.w }
    }
}

/// OpenXR's axes (x right, y up, z back) to the title's camera space
/// (x right, y forward, z up): a proper rotation, so vectors and the
/// vector part of quaternions map alike.
fn xr_to_title(v: V3) -> V3 {
    V3::new(v.x, -v.z, v.y)
}

fn q_xr_to_title(q: Q) -> Q {
    Q { w: q.w, x: q.x, y: -q.z, z: q.y }
}

/// The yaw of an OpenXR orientation (about y), radians.
fn yaw_of(q: Q) -> f32 {
    let forward = q.rotate(V3::new(0.0, 0.0, -1.0));
    (-forward.x).atan2(-forward.z)
}

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The head as the runtime last predicted it, in the LOCAL space.
#[derive(Clone, Copy, Debug)]
struct Head {
    orientation: Q,
    /// Midpoint of the eyes.
    center: V3,
    /// Each eye's position.
    eyes: [V3; 2],
    /// The widest half angles of the two eyes' views, radians:
    /// horizontal, vertical.
    half: [f32; 2],
}

static HEAD: Mutex<Option<Head>> = Mutex::new(None);
/// Where "straight ahead" is: yaw-only orientation and head position at
/// the last recentre.
static REFERENCE: Mutex<Option<(Q, V3)>> = Mutex::new(None);
/// The session runs and frames are taken.
static RUNNING: AtomicBool = AtomicBool::new(false);
/// VR could not start; nothing more is tried.
static FAILED: AtomicBool = AtomicBool::new(false);

const MONO: u8 = 2;

/// One published camera: which eye it was turned for and the pose that
/// eye had in the LOCAL space.
#[derive(Clone, Copy, Debug)]
struct Shot {
    /// The tagged field of view's bits.
    tag: u32,
    eye: u8,
    pose: xr::Posef,
    /// Vertical field of view, degrees (untagged value).
    fov: f32,
    /// The camera position published, title world.
    position: V3,
}

const SLOTS: usize = 16;
static SHOTS: Mutex<[Option<Shot>; SLOTS]> = Mutex::new([None; SLOTS]);
static NEXT_SLOT: AtomicU32 = AtomicU32::new(0);
static LAST_PUBLISHED: Mutex<Option<Shot>> = Mutex::new(None);
/// The shot of the frame being drawn, from its upscaler dispatch.
static CURRENT: Mutex<Option<(Shot, f32)>> = Mutex::new(None);
static NEXT_EYE: AtomicU32 = AtomicU32::new(0);

/// Counters for the log: frames matched by tag, by position, not at all,
/// presented without a dispatch.
static BY_TAG: AtomicU64 = AtomicU64::new(0);
static BY_POSITION: AtomicU64 = AtomicU64::new(0);
static UNMATCHED: AtomicU64 = AtomicU64::new(0);
static UNDISPATCHED: AtomicU64 = AtomicU64::new(0);
static PRESENTED: AtomicU64 = AtomicU64::new(0);

fn reference_for(head: &Head) -> (Q, V3) {
    let mut reference = held(&REFERENCE);
    *reference.get_or_insert_with(|| {
        let yaw = yaw_of(head.orientation);
        tracing::info!(yaw_degrees = yaw.to_degrees(), "VR: straight ahead set");
        (Q::yaw(yaw), head.center)
    })
}

/// Straight ahead is where the head looks now (the runtime's recentre,
/// or the player's key).
pub fn recenter() {
    *held(&REFERENCE) = None;
}

// ---------------------------------------------------------------------------
// The camera (title's camera thread)
// ---------------------------------------------------------------------------

/// How the title's published camera frame lays out its matrix rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// Rows right, forward, up, position.
    RightForwardUp,
    /// Rows right, up, back, position.
    RightUpBack,
}

static LAYOUT: Mutex<(Option<Layout>, u32, u32)> = Mutex::new((None, 0, 0));
static BAD_FRAMES: AtomicU64 = AtomicU64::new(0);
/// The level forward direction last used, for frames looking straight
/// up or down.
static LAST_FORWARD: Mutex<V3> = Mutex::new(V3::new(0.0, 1.0, 0.0));

fn read_row(frame: *const u8, row: usize) -> [f32; 4] {
    // SAFETY: the caller's frame holds four rows of four floats.
    unsafe { (frame.add(row * 16) as *const [f32; 4]).read_unaligned() }
}

fn write_row(frame: *mut u8, row: usize, v: V3) {
    let mut r = read_row(frame, row);
    r[0] = v.x;
    r[1] = v.y;
    r[2] = v.z;
    // SAFETY: as in `read_row`, writable.
    unsafe { (frame.add(row * 16) as *mut [f32; 4]).write_unaligned(r) };
}

fn v3(r: [f32; 4]) -> V3 {
    V3::new(r[0], r[1], r[2])
}

/// The layout of the frame's matrix, once seen: rows 0..3 orthonormal and
/// right-handed, the up row found by which one points up when the camera
/// looks about level.
fn layout(rows: [V3; 4]) -> Option<Layout> {
    let [a, b, c, p] = rows;
    let unit = |v: V3| (v.len() - 1.0).abs() < 0.02;
    if !(unit(a) && unit(b) && unit(c) && p.finite() && p.len() < 50_000.0) {
        return None;
    }
    if a.dot(b).abs() > 0.02 || a.dot(c).abs() > 0.02 || b.dot(c).abs() > 0.02 || a.cross(b).dot(c) < 0.98 {
        return None;
    }
    let mut state = held(&LAYOUT);
    if let Some(found) = state.0 {
        return Some(found);
    }
    if c.z > 0.8 && b.z.abs() < 0.6 {
        state.1 += 1;
    } else if b.z > 0.8 && c.z.abs() < 0.6 {
        state.2 += 1;
    }
    if state.1 >= 20 || state.2 >= 20 {
        let found = if state.1 >= state.2 { Layout::RightForwardUp } else { Layout::RightUpBack };
        tracing::info!(?found, votes = ?(state.1, state.2), "VR: camera frame layout found");
        state.0 = Some(found);
        return Some(found);
    }
    None
}

/// At the title's camera publish, on its camera thread: `frame` is the
/// camera frame about to be published (matrix rows at offset 0, a row
/// apart; position in the fourth row) and `fov` its vertical field of
/// view in degrees. Turns and moves the camera for the head and the eye
/// of this frame, and tags the field of view.
///
/// # Safety
/// `frame` points at the frame's first 0x40 bytes and `fov` at its field
/// of view, both readable and writable, for the duration of the call.
pub unsafe fn publish(frame: *mut u8, fov: *mut f32) {
    if !enabled() || !RUNNING.load(Acquire) {
        return;
    }
    let Some(head) = *held(&HEAD) else { return };
    let o = options();
    let rows = [0, 1, 2, 3].map(|i| v3(read_row(frame, i)));
    // SAFETY: the caller's field of view.
    let degrees = unsafe { fov.read_unaligned() };
    if !(1.0..=170.0).contains(&degrees) {
        return;
    }
    let Some(layout) = layout(rows) else {
        let bad = BAD_FRAMES.fetch_add(1, Relaxed);
        if bad == 0 || bad == 600 {
            let raw: Vec<[f32; 4]> = (0..6).map(|i| read_row(frame, i)).collect();
            tracing::warn!(?raw, degrees, "VR: the published camera frame does not look like a camera matrix (yet)");
        }
        return;
    };
    let (right, forward, up) = match layout {
        Layout::RightForwardUp => (rows[0], rows[1], rows[2]),
        Layout::RightUpBack => (rows[0], rows[2].mul(-1.0), rows[1]),
    };
    let position = rows[3];

    // The title's own pitch, for the look's drift check ([`look`]).
    GAME_PITCH.store(forward.z.clamp(-1.0, 1.0).asin().to_bits(), Relaxed);

    // The base the head turns from: the title's camera, or its yaw alone.
    let (mut base_right, mut base_forward, base_up) = if o.level {
        let flat = V3::new(forward.x, forward.y, 0.0).norm().or_else(|| {
            // Looking straight up or down: the up row's direction instead.
            let alt = if forward.z > 0.0 { up.mul(-1.0) } else { up };
            V3::new(alt.x, alt.y, 0.0).norm()
        });
        let f = match flat {
            Some(f) => {
                *held(&LAST_FORWARD) = f;
                f
            }
            None => *held(&LAST_FORWARD),
        };
        let u = V3::new(0.0, 0.0, 1.0);
        (f.cross(u), f, u)
    } else {
        (right, forward, up)
    };

    let (reference_q, reference_p) = reference_for(&head);
    let eye = if o.stereo { (NEXT_EYE.fetch_add(1, Relaxed) & 1) as u8 } else { MONO };
    let eye_xr = if eye == MONO { head.center } else { head.eyes[eye as usize] };

    // What the picture's yaw is measured from. Steering: the title's yaw
    // already holds the head's turns (given at its look input), so the
    // head's own yaw comes out and only its pitch and roll are added, plus
    // whatever turn the title has not been given (while its look is
    // locked, as in a cutscene). Not steering: straight ahead at the last
    // recentre.
    let steering = o.head && o.level && steers();
    let frame_of_head = if steering {
        let residual = residual_yaw();
        if residual != 0.0 {
            let (s, c) = residual.sin_cos();
            let turned = V3::new(base_forward.x * c - base_forward.y * s, base_forward.x * s + base_forward.y * c, 0.0);
            base_forward = turned;
            base_right = turned.cross(base_up);
        }
        Q::yaw(yaw_of(head.orientation))
    } else {
        reference_q
    };

    // The head relative to that, in the title's camera space.
    let relative = frame_of_head.conj().mul(head.orientation);
    let turn = if o.head { q_xr_to_title(relative) } else { Q::IDENTITY };
    let to_world = |local: V3| base_right.mul(local.x).add(base_forward.mul(local.y)).add(base_up.mul(local.z));
    let new_right = to_world(turn.rotate(V3::new(1.0, 0.0, 0.0)));
    let new_forward = to_world(turn.rotate(V3::new(0.0, 1.0, 0.0)));
    let new_up = to_world(turn.rotate(V3::new(0.0, 0.0, 1.0)));

    // The eye's place relative to the reference head position: leaning
    // (if on) and the eye's own offset from the head's centre.
    let offset_xr = if o.lean { eye_xr.sub(reference_p) } else { eye_xr.sub(head.center) };
    let mut offset = xr_to_title(frame_of_head.conj().rotate(offset_xr));
    if !o.head {
        offset = V3::default();
    }
    if o.crouch > 0.0 {
        // Ducking crouches the character instead ([`crouch_button`]): the
        // camera follows the head down only a little.
        offset.z = offset.z.max(-0.15);
    }
    if offset.len() > 1.0 {
        offset = offset.mul(1.0 / offset.len());
    }
    let new_position = position.add(to_world(offset).mul(o.scale));

    match layout {
        Layout::RightForwardUp => {
            write_row(frame, 0, new_right);
            write_row(frame, 1, new_forward);
            write_row(frame, 2, new_up);
        }
        Layout::RightUpBack => {
            write_row(frame, 0, new_right);
            write_row(frame, 1, new_up);
            write_row(frame, 2, new_forward.mul(-1.0));
        }
    }
    write_row(frame, 3, new_position);

    // The headset's field of view, the title's zooms kept as ratios of its
    // usual first-person lens.
    let degrees = if o.fill && head.half[1] > 0.3 {
        let wanted = (head.half[1].tan() / (USUAL_LENS_DEGREES.to_radians() * 0.5).tan()) as f64;
        let half = ((f64::from(degrees).to_radians() * 0.5).tan() * wanted).atan();
        ((half * 2.0).to_degrees() as f32).clamp(1.0, MAX_LENS_DEGREES)
    } else {
        degrees
    };

    let slot = NEXT_SLOT.fetch_add(1, Relaxed) as usize % SLOTS;
    let tag = (degrees.to_bits() & !0xF) | slot as u32;
    // SAFETY: the caller's field of view.
    unsafe { fov.write_unaligned(f32::from_bits(tag)) };
    let pose = if o.head {
        xr::Posef { orientation: head.orientation.to_xr(), position: eye_xr.to_xr() }
    } else {
        xr::Posef { orientation: reference_q.to_xr(), position: reference_p.to_xr() }
    };
    let shot = Shot { tag, eye, pose, fov: degrees, position: new_position };
    held(&SHOTS)[slot] = Some(shot);
    *held(&LAST_PUBLISHED) = Some(shot);
}

/// The title's usual first-person vertical lens, degrees (`apps/larp`
/// `first_person_fov.rs`), which the headset's view replaces.
const USUAL_LENS_DEGREES: f32 = 54.0;
/// The widest vertical lens the title's frame copy takes is 130 degrees;
/// a little less keeps clear of its edge.
const MAX_LENS_DEGREES: f32 = 125.0;

/// The title's camera pitch as last published (radians, before ours).
static GAME_PITCH: AtomicU32 = AtomicU32::new(0x7fc0_0000);

/// The head's turns as given to the title's look input ([`look`]).
#[derive(Default)]
struct Look {
    started: bool,
    /// The head's yaw last seen (radians, -pi..pi) and its unwrapped sum.
    last_raw: f32,
    total: f32,
    /// How much of `total` the title has been given.
    injected: f32,
    /// The head's pitch last given.
    injected_pitch: f32,
    /// The engine tick of the last delta, and the delta (one per tick,
    /// for each camera reading the look that tick).
    tick: u32,
    delta: (f32, f32),
    given: u64,
    /// The look was locked since the last delta: what the head turned
    /// meanwhile is not given (the title's camera picks up where it is).
    was_locked: bool,
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    started: false,
    last_raw: 0.0,
    total: 0.0,
    injected: 0.0,
    injected_pitch: 0.0,
    tick: 0,
    delta: (0.0, 0.0),
    given: 0,
    was_locked: true,
});

/// The head's yaw and pitch in the LOCAL space, radians (yaw positive to
/// the left, pitch positive up).
fn head_angles(q: Q) -> (f32, f32) {
    let f = q.rotate(V3::new(0.0, 0.0, -1.0));
    ((-f.x).atan2(-f.z), f.y.clamp(-1.0, 1.0).asin())
}

fn wrap(a: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let mut a = a % tau;
    if a > std::f32::consts::PI {
        a -= tau;
    } else if a < -std::f32::consts::PI {
        a += tau;
    }
    a
}

fn advance(l: &mut Look, yaw: f32, pitch: f32) {
    if !l.started {
        l.started = true;
        l.last_raw = yaw;
        l.injected_pitch = pitch;
        return;
    }
    l.total += wrap(yaw - l.last_raw);
    l.last_raw = yaw;
}

/// The head steers the title's camera: on, and the title's look input has
/// taken a turn of ours.
fn steers() -> bool {
    options().steer && held(&LOOK).given > 0
}

/// The head's turn the title has not been given, radians.
fn residual_yaw() -> f32 {
    let Some(head) = *held(&HEAD) else { return 0.0 };
    let (yaw, pitch) = head_angles(head.orientation);
    let mut l = held(&LOOK);
    advance(&mut l, yaw, pitch);
    l.total - l.injected
}

/// At the title's look input (`larp_hle::mouselook`), for each camera that
/// reads it: the head's turn since the last engine tick (`tick_ms`), as
/// heading and pitch radians to add, the way a stick or the mouse turns
/// the camera. `locked`: the title locks its look this tick (a cutscene, a
/// minigame); `block_locked`: this camera's look is locked. None: nothing
/// to give this camera.
pub fn look(tick_ms: u32, locked: bool, block_locked: bool) -> Option<(f32, f32)> {
    if !enabled() || !RUNNING.load(Acquire) || !options().steer || !options().head || !options().level {
        return None;
    }
    let head = (*held(&HEAD))?;
    let (yaw, pitch) = head_angles(head.orientation);
    let mut l = held(&LOOK);
    advance(&mut l, yaw, pitch);
    if locked {
        l.was_locked = true;
        return None;
    }
    if block_locked {
        return None;
    }
    if l.given > 0 && l.tick == tick_ms {
        return Some(l.delta);
    }
    if std::mem::take(&mut l.was_locked) {
        l.injected = l.total;
    }
    let dh = l.total - l.injected;
    l.injected = l.total;
    let mut dp = pitch - l.injected_pitch;
    l.injected_pitch = pitch;
    // The title's pitch drifts from the head's (its limits, its own
    // levelling): pulled back a little each tick.
    let game = f32::from_bits(GAME_PITCH.load(Relaxed));
    if game.is_finite() {
        let error = pitch - game;
        if error.abs() > 0.01 {
            dp += (error * 0.2).clamp(-0.03, 0.03);
        }
    }
    l.tick = tick_ms;
    l.delta = (dh, dp);
    if l.given == 0 {
        tracing::info!("VR: the head steers the game's camera");
    }
    l.given += 1;
    Some((dh, dp))
}

struct Crouch {
    crouched: bool,
    since: Option<Instant>,
    tap_until: Option<Instant>,
}

static CROUCH: Mutex<Crouch> = Mutex::new(Crouch { crouched: false, since: None, tap_until: None });

/// The left stick is to be held down now: the player ducked (or stood up
/// again) and the character's crouch is to follow, by one tap.
pub fn crouch_button() -> bool {
    let threshold = options().crouch;
    if !enabled() || threshold <= 0.0 || !RUNNING.load(Acquire) {
        return false;
    }
    let Some(head) = *held(&HEAD) else { return false };
    let Some((_, reference_p)) = *held(&REFERENCE) else { return false };
    let drop = reference_p.y - head.center.y;
    let now = Instant::now();
    let mut c = held(&CROUCH);
    let want = if c.crouched { drop > threshold - 0.12 } else { drop > threshold };
    if want != c.crouched {
        let since = *c.since.get_or_insert(now);
        if now.duration_since(since) > Duration::from_millis(200) {
            c.crouched = want;
            c.since = None;
            c.tap_until = Some(now + Duration::from_millis(120));
            tracing::info!(crouched = want, drop, "VR: crouch follows the head");
        }
    } else {
        c.since = None;
    }
    c.tap_until.is_some_and(|t| now < t)
}

// ---------------------------------------------------------------------------
// The frame being drawn (render thread)
// ---------------------------------------------------------------------------

/// At the frame's upscaler dispatch: `fov` the dispatch's field of view
/// and `camera` the frame's camera from the title's viewport record.
/// Finds which published camera the frame was drawn from.
pub(crate) fn dispatched(fov: f32, camera: Option<crate::dlssfg::Camera>) {
    if !RUNNING.load(Acquire) {
        return;
    }
    let shots = *held(&SHOTS);
    let candidates = [Some(fov.to_bits()), camera.map(|c| c.fov_degrees.to_bits())];
    let by_tag = shots.iter().flatten().find(|s| candidates.contains(&Some(s.tag))).copied();
    let aspect = camera.map(|c| c.aspect).filter(|a| a.is_finite() && *a > 0.1).unwrap_or(0.0);
    let found = by_tag.map(|s| (s, true)).or_else(|| {
        let c = camera?;
        let p = V3::new(c.matrix[3][0], c.matrix[3][1], c.matrix[3][2]);
        shots
            .iter()
            .flatten()
            .map(|s| (s, s.position.sub(p).len()))
            .filter(|(_, d)| *d < 0.03)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(s, _)| (*s, false))
    });
    match found {
        Some((shot, tagged)) => {
            if tagged { &BY_TAG } else { &BY_POSITION }.fetch_add(1, Relaxed);
            *held(&CURRENT) = Some((shot, aspect));
        }
        None => {
            UNMATCHED.fetch_add(1, Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// OpenXR
// ---------------------------------------------------------------------------

/// The active runtime's `xrGetInstanceProcAddr`, from its manifest: the
/// way the Khronos loader finds it, without the loader.
fn runtime() -> Result<xr::sys::pfn::GetInstanceProcAddr, String> {
    let manifest = match std::env::var("XR_RUNTIME_JSON") {
        Ok(path) if !path.trim().is_empty() => path,
        _ => active_runtime_manifest().ok_or("no active OpenXR runtime in the registry (open SteamVR or Meta Quest Link first)")?,
    };
    let text = std::fs::read_to_string(&manifest).map_err(|e| format!("{manifest}: {e}"))?;
    let library = json_string(&text, "library_path").ok_or_else(|| format!("{manifest}: no library_path"))?;
    let library = library.replace("\\\\", "\\").replace("\\/", "/");
    let path = {
        let p = std::path::PathBuf::from(&library);
        if p.is_absolute() { p } else { std::path::Path::new(&manifest).parent().unwrap_or(std::path::Path::new(".")).join(p) }
    };
    tracing::info!(manifest = %manifest, library = %path.display(), "VR: OpenXR runtime");
    let wide: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().chain(Some(0)).collect();
    // SAFETY: a nul-terminated path; the runtime stays loaded for the process.
    let module = unsafe { windows_sys::Win32::System::LibraryLoader::LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err(format!("could not load {}", path.display()));
    }
    // SAFETY: a loaded module and a nul-terminated name.
    let negotiate = unsafe {
        windows_sys::Win32::System::LibraryLoader::GetProcAddress(module, c"xrNegotiateLoaderRuntimeInterface".as_ptr().cast())
    }
    .ok_or("the runtime has no xrNegotiateLoaderRuntimeInterface")?;
    // SAFETY: the export's documented signature.
    let negotiate: xr::sys::pfn::NegotiateLoaderRuntimeInterface = unsafe { std::mem::transmute(negotiate) };
    let info = xr::sys::NegotiateLoaderInfo {
        struct_type: xr::sys::NegotiateLoaderInfo::TYPE,
        struct_version: xr::sys::NegotiateLoaderInfo::VERSION,
        struct_size: size_of::<xr::sys::NegotiateLoaderInfo>(),
        min_interface_version: 1,
        max_interface_version: 1,
        min_api_version: xr::Version::new(1, 0, 0),
        max_api_version: xr::Version::new(1, 0x3ff, 0xfff),
    };
    let mut request = xr::sys::NegotiateRuntimeRequest {
        struct_type: xr::sys::NegotiateRuntimeRequest::TYPE,
        struct_version: xr::sys::NegotiateRuntimeRequest::VERSION,
        struct_size: size_of::<xr::sys::NegotiateRuntimeRequest>(),
        runtime_interface_version: 0,
        runtime_api_version: xr::Version::new(0, 0, 0),
        get_instance_proc_addr: None,
    };
    // SAFETY: both structures filled as the negotiation asks.
    let result = unsafe { negotiate(&info, &mut request) };
    if result != xr::sys::Result::SUCCESS {
        return Err(format!("runtime negotiation failed ({result:?})"));
    }
    request.get_instance_proc_addr.ok_or_else(|| "the runtime gave no xrGetInstanceProcAddr".to_owned())
}

fn active_runtime_manifest() -> Option<String> {
    use windows_sys::Win32::System::Registry::*;
    let key: Vec<u16> = "SOFTWARE\\Khronos\\OpenXR\\1".encode_utf16().chain(Some(0)).collect();
    let name: Vec<u16> = "ActiveRuntime".encode_utf16().chain(Some(0)).collect();
    let mut buffer = vec![0u16; 1024];
    let mut size = (buffer.len() * 2) as u32;
    // SAFETY: nul-terminated names and a buffer of `size` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut size,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// The string value of `"key": "..."` in a small JSON document.
fn json_string(text: &str, key: &str) -> Option<String> {
    let at = text.find(&format!("\"{key}\""))?;
    let rest = &text[at + key.len() + 2..];
    let rest = &rest[rest.find(':')? + 1..];
    let start = rest.find('"')? + 1;
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest[start..].chars() {
        if escaped {
            out.push('\\');
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

/// A swap chain and its images.
struct Chain {
    swapchain: xr::Swapchain<xr::D3D12>,
    images: Vec<ID3D12Resource>,
    size: [u32; 2],
    /// The images are typeless: drawn through a view of `VIEW_FORMAT`.
    typeless: bool,
    /// The images' own format, drawn in when they are not typeless.
    format: DXGI_FORMAT,
}

// SAFETY: OpenXR handles may be used from any thread when calls on one
// handle are externally synchronised, which `XR` (a mutex) does; the D3D12
// resources are free-threaded.
unsafe impl Send for Chain {}

/// sRGB-encoded 8-bit: the title's pictures are already gamma encoded, so
/// they are drawn through a plain UNORM view into an sRGB image.
const CHAIN_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
const VIEW_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
const HUD_SIZE: [u32; 2] = [1920, 1080];

/// What the present thread hands the frame loop: per eye, the latest
/// released picture and its pose and field of view.
#[derive(Clone, Copy)]
struct Shown {
    pose: xr::Posef,
    fov: xr::Fovf,
}

struct Chains {
    /// Left, right (in mono only the first is used).
    eyes: [Option<Chain>; 2],
    hud: Option<Chain>,
    shown: [Option<Shown>; 2],
    /// The latest picture was drawn for both eyes (no camera of ours).
    mono: bool,
    hud_shown: bool,
    /// An image acquired and drawn but not released yet: which chain
    /// (0, 1, 2 = HUD) and the flight it was drawn in.
    pending: Vec<(usize, u64)>,
    pending_shown: Option<(usize, Shown, bool)>,
    pending_hud: bool,
    /// Lists of ours and the flight each last went with.
    lists: Vec<(crate::host::HostList, u64)>,
}

// SAFETY: see `Chain`; the lists are used under the same mutex.
unsafe impl Send for Chains {}

struct Xr {
    session: xr::Session<xr::D3D12>,
    chains: Mutex<Chains>,
}

// SAFETY: see `Chain`.
unsafe impl Send for Xr {}
unsafe impl Sync for Xr {}

static XR: OnceLock<Option<Xr>> = OnceLock::new();

fn start(host: &crate::host::Host) -> Option<Xr> {
    match try_start(host) {
        Ok(x) => Some(x),
        Err(e) => {
            FAILED.store(true, Release);
            tracing::error!("VR: not started: {e}");
            eprintln!("VR: not started: {e}");
            None
        }
    }
}

fn try_start(host: &crate::host::Host) -> Result<Xr, String> {
    let gipa = runtime()?;
    // SAFETY: the runtime's own xrGetInstanceProcAddr.
    let entry = unsafe { xr::Entry::from_get_instance_proc_addr(gipa, &()) }.map_err(|e| format!("entry: {e}"))?;
    let available = entry.enumerate_extensions().map_err(|e| format!("extensions: {e}"))?;
    if !available.khr_d3d12_enable {
        return Err("the OpenXR runtime does not support Direct3D 12".into());
    }
    let mut wanted = xr::ExtensionSet::default();
    wanted.khr_d3d12_enable = true;
    let instance = entry
        .create_instance(
            &xr::ApplicationInfo {
                application_name: "VODKA VR",
                application_version: 1,
                engine_name: "VODKA",
                engine_version: 1,
                api_version: xr::Version::new(1, 0, 0),
            },
            &wanted,
            &[],
            &(),
        )
        .map_err(|e| format!("instance: {e}"))?;
    if let Ok(props) = instance.properties() {
        tracing::info!(runtime = %props.runtime_name, version = %props.runtime_version, "VR: OpenXR instance");
    }
    let system = instance
        .system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)
        .map_err(|e| format!("no headset found ({e}); is the Quest connected (Link / Air Link / Steam Link)?"))?;
    let requirements = instance.graphics_requirements::<xr::D3D12>(system).map_err(|e| format!("requirements: {e}"))?;
    // SAFETY: plain reads of a LUID (eight bytes) each.
    let wanted_luid: u64 = unsafe { std::mem::transmute_copy(&requirements.adapter_luid) };
    // SAFETY: a live device.
    let ours = unsafe { host.device.GetAdapterLuid() };
    let ours_luid = (u64::from(ours.HighPart as u32) << 32) | u64::from(ours.LowPart);
    if wanted_luid != ours_luid {
        tracing::warn!(
            runtime = format_args!("{wanted_luid:#x}"),
            ours = format_args!("{ours_luid:#x}"),
            "VR: the headset's runtime wants another graphics adapter than the game uses"
        );
    }
    // SAFETY: the host's live device and graphics queue, kept for the
    // process; the runtime submits on that queue, which is free-threaded.
    let (session, waiter, stream) = unsafe {
        instance.create_session::<xr::D3D12>(
            system,
            &xr::d3d::SessionCreateInfoD3D12 {
                device: host.device.as_raw().cast(),
                queue: host.graphics_queue().as_raw().cast(),
            },
        )
    }
    .map_err(|e| format!("session: {e}"))?;
    let formats = session.enumerate_swapchain_formats().unwrap_or_default();
    if !formats.contains(&(CHAIN_FORMAT.0 as u32)) {
        return Err(format!("the runtime offers no R8G8B8A8 sRGB images (offers {formats:?})"));
    }
    let local = session
        .create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)
        .map_err(|e| format!("space: {e}"))?;
    let view = session
        .create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)
        .map_err(|e| format!("view space: {e}"))?;
    let x = Xr {
        session: session.clone(),
        chains: Mutex::new(Chains {
            eyes: [None, None],
            hud: None,
            shown: [None, None],
            mono: true,
            hud_shown: false,
            pending: Vec::new(),
            pending_shown: None,
            pending_hud: false,
            lists: Vec::new(),
        }),
    };
    let loop_state = LoopState { instance, session, waiter, stream, local, view };
    std::thread::Builder::new()
        .name("vr frame loop".into())
        .spawn(move || frame_loop(loop_state))
        .map_err(|e| format!("thread: {e}"))?;
    tracing::info!("VR: session made; put the headset on");
    eprintln!("VR: ligado. Coloque o oculos.");
    Ok(x)
}

struct LoopState {
    instance: xr::Instance,
    session: xr::Session<xr::D3D12>,
    waiter: xr::FrameWaiter,
    stream: xr::FrameStream<xr::D3D12>,
    local: xr::Space,
    view: xr::Space,
}

// SAFETY: moved once to the loop's thread.
unsafe impl Send for LoopState {}

fn frame_loop(mut s: LoopState) {
    let mut events = xr::EventDataBuffer::new();
    let mut running = false;
    let mut last_log = Instant::now();
    loop {
        while let Ok(Some(event)) = s.instance.poll_event(&mut events) {
            use xr::Event::*;
            match event {
                SessionStateChanged(e) => {
                    let state = e.state();
                    tracing::info!(?state, "VR: session state");
                    match state {
                        xr::SessionState::READY => {
                            if let Err(e) = s.session.begin(xr::ViewConfigurationType::PRIMARY_STEREO) {
                                tracing::error!("VR: session not begun: {e}");
                            } else {
                                running = true;
                                RUNNING.store(true, Release);
                            }
                        }
                        xr::SessionState::STOPPING => {
                            running = false;
                            RUNNING.store(false, Release);
                            let _ = s.session.end();
                        }
                        xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => {
                            RUNNING.store(false, Release);
                            tracing::warn!("VR: the runtime ended the session");
                            return;
                        }
                        _ => {}
                    }
                }
                ReferenceSpaceChangePending(_) => {
                    tracing::info!("VR: recentred by the runtime");
                    recenter();
                }
                InstanceLossPending(_) => {
                    RUNNING.store(false, Release);
                    tracing::warn!("VR: the runtime is going away");
                    return;
                }
                _ => {}
            }
        }
        if !running {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }
        let state = match s.waiter.wait() {
            Ok(state) => state,
            Err(e) => {
                tracing::warn!("VR: wait frame: {e}");
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        if let Err(e) = s.stream.begin() {
            tracing::warn!("VR: begin frame: {e}");
            continue;
        }
        if let Ok((flags, views)) =
            s.session.locate_views(xr::ViewConfigurationType::PRIMARY_STEREO, state.predicted_display_time, &s.local)
            && flags.contains(xr::ViewStateFlags::ORIENTATION_VALID)
            && views.len() >= 2
            && let Some(orientation) = Q::from_xr(views[0].pose.orientation).normalized()
        {
            let eyes = [V3::from_xr(views[0].pose.position), V3::from_xr(views[1].pose.position)];
            let widest = |f: fn(&xr::Fovf) -> f32| views.iter().take(2).map(|v| f(&v.fov)).fold(0.0f32, f32::max);
            let half = [
                widest(|f| f.angle_right.max(-f.angle_left)),
                widest(|f| f.angle_up.max(-f.angle_down)),
            ];
            *held(&HEAD) = Some(Head { orientation, center: eyes[0].add(eyes[1]).mul(0.5), eyes, half });
        }
        let ended = {
            let Some(Some(x)) = XR.get() else {
                let _ = s.stream.end(state.predicted_display_time, xr::EnvironmentBlendMode::OPAQUE, &[]);
                continue;
            };
            let chains = held(&x.chains);
            submit(&mut s, &chains, state)
        };
        if let Err(e) = ended {
            tracing::warn!("VR: end frame: {e}");
        }
        if last_log.elapsed() > Duration::from_secs(30) {
            last_log = Instant::now();
            tracing::info!(
                presented = PRESENTED.load(Relaxed),
                by_tag = BY_TAG.load(Relaxed),
                by_position = BY_POSITION.load(Relaxed),
                unmatched = UNMATCHED.load(Relaxed),
                without_dispatch = UNDISPATCHED.load(Relaxed),
                bad_camera_frames = BAD_FRAMES.load(Relaxed),
                "VR: frames"
            );
        }
    }
}

fn submit(s: &mut LoopState, chains: &Chains, state: xr::FrameState) -> xr::Result<()> {
    let time = state.predicted_display_time;
    if !state.should_render {
        return s.stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[]);
    }
    let stereo = options().stereo && !chains.mono;
    // Which chain and picture each eye shows.
    let pick = |eye: usize| -> Option<(&Chain, Shown)> {
        if stereo {
            Some((chains.eyes[eye].as_ref()?, chains.shown[eye]?))
        } else {
            let shown = chains.shown[0]?;
            Some((chains.eyes[0].as_ref()?, shown))
        }
    };
    let (Some((left, left_shown)), Some((right, right_shown))) = (pick(0), pick(1)) else {
        return s.stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[]);
    };
    let rect = |c: &Chain| xr::Rect2Di {
        offset: xr::Offset2Di { x: 0, y: 0 },
        extent: xr::Extent2Di { width: c.size[0] as i32, height: c.size[1] as i32 },
    };
    let views = [
        xr::CompositionLayerProjectionView::new()
            .pose(left_shown.pose)
            .fov(left_shown.fov)
            .sub_image(xr::SwapchainSubImage::new().swapchain(&left.swapchain).image_rect(rect(left)).image_array_index(0)),
        xr::CompositionLayerProjectionView::new()
            .pose(right_shown.pose)
            .fov(right_shown.fov)
            .sub_image(xr::SwapchainSubImage::new().swapchain(&right.swapchain).image_rect(rect(right)).image_array_index(0)),
    ];
    let projection = xr::CompositionLayerProjection::new().space(&s.local).views(&views);
    let o = options();
    let hud = chains.hud.as_ref().filter(|_| chains.hud_shown).map(|h| {
        let height = o.hud_width * HUD_SIZE[1] as f32 / HUD_SIZE[0] as f32;
        xr::CompositionLayerQuad::new()
            .space(&s.view)
            .layer_flags(xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA)
            .eye_visibility(xr::EyeVisibility::BOTH)
            .sub_image(xr::SwapchainSubImage::new().swapchain(&h.swapchain).image_rect(rect(h)).image_array_index(0))
            .pose(xr::Posef {
                orientation: xr::Quaternionf::IDENTITY,
                position: xr::Vector3f { x: 0.0, y: 0.0, z: -o.hud_distance },
            })
            .size(xr::Extent2Df { width: o.hud_width, height })
    });
    match &hud {
        Some(quad) => s.stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[&projection, quad]),
        None => s.stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[&projection]),
    }
}

fn make_chain(session: &xr::Session<xr::D3D12>, size: [u32; 2]) -> Result<Chain, String> {
    let swapchain = session
        .create_swapchain(&xr::SwapchainCreateInfo {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::SAMPLED,
            format: CHAIN_FORMAT.0 as u32,
            sample_count: 1,
            width: size[0],
            height: size[1],
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        })
        .map_err(|e| format!("swap chain: {e}"))?;
    let raw = swapchain.enumerate_images().map_err(|e| format!("images: {e}"))?;
    let images: Vec<ID3D12Resource> = raw
        .iter()
        // SAFETY: live resources of the runtime's for the swap chain's life.
        .filter_map(|&p| {
            let raw = p as *mut c_void;
            // SAFETY: as above.
            unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()
        })
        .collect();
    let first = images.first().ok_or("no images")?;
    // SAFETY: a live resource.
    let desc = unsafe { first.GetDesc() };
    let typeless = desc.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS;
    tracing::info!(
        width = size[0],
        height = size[1],
        images = images.len(),
        format = desc.Format.0,
        typeless,
        "VR: swap chain made"
    );
    if !typeless {
        tracing::warn!(format = desc.Format.0, "VR: the runtime's images are not typeless; colours may look too bright");
    }
    Ok(Chain { swapchain, images, size, typeless, format: desc.Format })
}

// ---------------------------------------------------------------------------
// The title's present (render thread)
// ---------------------------------------------------------------------------

/// The title presents `shown` (`format` as the window shows it, `size`)
/// with `over` (HUD planes, each with the format it is read in): the
/// picture goes to the eye its camera was turned for, the planes to the
/// HUD.
pub(crate) fn present(
    host: &crate::host::Host,
    shown: &crate::resource::HostTexture,
    format: DXGI_FORMAT,
    size: [u32; 2],
    over: &[(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)],
) {
    if FAILED.load(Relaxed) {
        return;
    }
    let Some(x) = XR.get_or_init(|| start(host)) else { return };
    if !RUNNING.load(Acquire) {
        return;
    }
    let _zone = larp_tracy::zone!("vr: present");
    PRESENTED.fetch_add(1, Relaxed);
    let o = options();
    let current = held(&CURRENT).take();
    let (shot, aspect) = match current {
        Some(c) => c,
        None => {
            // No dispatch told us (no upscaler of ours this frame): the
            // camera published last is the best guess.
            UNDISPATCHED.fetch_add(1, Relaxed);
            match *held(&LAST_PUBLISHED) {
                Some(s) => (s, 0.0),
                None => {
                    // No camera of ours at all: a still screen straight ahead.
                    let Some(head) = *held(&HEAD) else { return };
                    let (q, p) = reference_for(&head);
                    let pose = xr::Posef { orientation: q.to_xr(), position: p.to_xr() };
                    (Shot { tag: 0, eye: MONO, pose, fov: 60.0, position: V3::default() }, 0.0)
                }
            }
        }
    };
    let aspect = if aspect > 0.1 { aspect } else { size[0] as f32 / size[1].max(1) as f32 };
    let half_v = (shot.fov.to_radians() * 0.5).clamp(0.05, 1.5);
    let half_h = (half_v.tan() * aspect).atan();
    let fov = xr::Fovf { angle_left: -half_h, angle_right: half_h, angle_up: half_v, angle_down: -half_v };
    let eye = if o.stereo && shot.eye != MONO { shot.eye as usize } else { 0 };
    let picture = Shown { pose: shot.pose, fov };

    let mut chains = held(&x.chains);
    let chains = &mut *chains;
    // What was drawn last time is released once its flight has run.
    settle(chains, true);
    if chains.eyes[eye].as_ref().is_none_or(|c| c.size != size) {
        chains.eyes[eye] = None;
        chains.shown[eye] = None;
        match make_chain(&x.session, size) {
            Ok(c) => chains.eyes[eye] = Some(c),
            Err(e) => {
                tracing::warn!("VR: {e}");
                return;
            }
        }
    }
    if chains.hud.is_none() && !over.is_empty() {
        match make_chain(&x.session, HUD_SIZE) {
            Ok(c) => chains.hud = Some(c),
            Err(e) => tracing::warn!("VR: HUD: {e}"),
        }
    }

    // A list of ours that has finished its last flight.
    let finished = crate::host::finished_flights();
    let slot = chains.lists.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
        let list = host.new_list().ok()?;
        list.close();
        chains.lists.push((list, 0));
        Some(chains.lists.len() - 1)
    });
    let Some(slot) = slot else { return };

    let mut acquired: Vec<(usize, ID3D12Resource, bool, DXGI_FORMAT)> = Vec::new();
    for (index, chain) in [(eye, chains.eyes[eye].as_mut()), (2, if over.is_empty() { None } else { chains.hud.as_mut() })] {
        let Some(chain) = chain else { continue };
        let Ok(i) = chain.swapchain.acquire_image() else { continue };
        if chain.swapchain.wait_image(xr::Duration::from_nanos(100_000_000)).is_err() {
            // Not ours to draw into yet: give it straight back.
            let _ = chain.swapchain.release_image();
            continue;
        }
        let draw_format = if chain.typeless { VIEW_FORMAT } else { chain.format };
        acquired.push((index, chain.images[i as usize].clone(), chain.typeless, draw_format));
    }
    if acquired.is_empty() {
        return;
    }
    let copy = &chains.lists[slot].0;
    copy.reset();
    copy.note_gpu_work();
    let list = &copy.list;
    let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
    for plane in over {
        let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
        read.extend(there);
        unread.extend(from);
    }
    crate::barriers::record_textures(list, &read);
    for (index, image, typeless, draw_format) in &acquired {
        if *index == 2 {
            for (n, plane) in over.iter().enumerate() {
                crate::planes::record_viewed(host, list, image, HUD_SIZE, *draw_format, &plane.0.texture, plane.1, n > 0, *typeless);
            }
        } else {
            crate::planes::record_viewed(host, list, image, size, *draw_format, &shown.texture, format, false, *typeless);
        }
    }
    crate::barriers::record_textures(list, &unread);
    copy.close();
    let flown = host.execute_own(copy);
    chains.lists[slot].1 = flown;
    for (index, ..) in &acquired {
        chains.pending.push((*index, flown));
    }
    chains.pending_shown = acquired.iter().any(|a| a.0 != 2).then_some((eye, picture, shot.eye == MONO));
    chains.pending_hud = acquired.iter().any(|a| a.0 == 2);
    if over.is_empty() {
        chains.hud_shown = false;
    }
    // Released now if the flight already ran (or was waited for).
    settle(chains, false);
}

/// Releases what was drawn once the flight that drew it has run: waiting
/// for it (a little) if `wait`.
fn settle(chains: &mut Chains, wait: bool) {
    if chains.pending.is_empty() {
        return;
    }
    let needed = chains.pending.iter().map(|p| p.1).max().unwrap_or(0);
    let started = Instant::now();
    while needed > crate::host::finished_flights() {
        if !wait || started.elapsed() > Duration::from_millis(100) {
            if wait {
                tracing::warn!("VR: a picture's flight is late; shown anyway");
                break;
            }
            return;
        }
        std::thread::yield_now();
    }
    for (index, _) in std::mem::take(&mut chains.pending) {
        let chain = if index == 2 { chains.hud.as_mut() } else { chains.eyes[index].as_mut() };
        if let Some(chain) = chain {
            let _ = chain.swapchain.release_image();
        }
    }
    if let Some((eye, shown, mono)) = chains.pending_shown.take() {
        chains.shown[eye] = Some(shown);
        chains.mono = mono;
    }
    if std::mem::take(&mut chains.pending_hud) {
        chains.hud_shown = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: V3, b: V3) -> bool {
        a.sub(b).len() < 1e-4
    }

    #[test]
    fn axes_map_to_the_titles_space() {
        // OpenXR forward (-z) is the title's forward (+y); up is up.
        assert!(close(xr_to_title(V3::new(0.0, 0.0, -1.0)), V3::new(0.0, 1.0, 0.0)));
        assert!(close(xr_to_title(V3::new(0.0, 1.0, 0.0)), V3::new(0.0, 0.0, 1.0)));
        // A yaw to the left in OpenXR is a turn to the left in the title.
        let left = Q::yaw(90f32.to_radians());
        let forward = q_xr_to_title(left).rotate(V3::new(0.0, 1.0, 0.0));
        assert!(close(forward, V3::new(-1.0, 0.0, 0.0)), "{forward:?}");
        assert!(close(xr_to_title(left.rotate(V3::new(0.0, 0.0, -1.0))), forward));
    }

    #[test]
    fn head_angles_and_wrap() {
        let q = Q::yaw(40f32.to_radians());
        let (yaw, pitch) = head_angles(q);
        assert!((yaw.to_degrees() - 40.0).abs() < 1e-3 && pitch.abs() < 1e-4);
        // Pitch up 30 degrees about OpenXR's x axis.
        let (s, c) = (15f32.to_radians().sin(), 15f32.to_radians().cos());
        let up = Q { w: c, x: s, y: 0.0, z: 0.0 };
        assert!((head_angles(up).1.to_degrees() - 30.0).abs() < 1e-3);
        assert!((wrap(350f32.to_radians()).to_degrees() + 10.0).abs() < 1e-3);
        // Unwrapping across the seam keeps adding small turns.
        let mut l = Look::default();
        advance(&mut l, 179f32.to_radians(), 0.0);
        advance(&mut l, -179f32.to_radians(), 0.0);
        assert!((l.total.to_degrees() - 2.0).abs() < 1e-3);
    }

    #[test]
    fn yaw_is_read_back() {
        for d in [-170.0f32, -45.0, 0.0, 30.0, 120.0] {
            assert!((yaw_of(Q::yaw(d.to_radians())).to_degrees() - d).abs() < 1e-3);
        }
    }

    #[test]
    fn manifest_library_path() {
        let text = r#"{ "file_format_version": "1.0.0", "runtime": { "library_path": ".\\bin\\win64\\vrclient_x64.dll", "name": "SteamVR" } }"#;
        assert_eq!(json_string(text, "library_path").unwrap().replace("\\\\", "\\"), ".\\bin\\win64\\vrclient_x64.dll");
    }
}
