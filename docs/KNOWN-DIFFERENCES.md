---
title: Known Differences
parent: Guides
nav_order: 4
---

# Known differences from the N64

This fork of libultraship is shared by [plethron](https://github.com/team-hippodrome/plethron) (Pokémon Stadium
Zero) and [stadion](https://github.com/team-hippodrome/stadion) (Pokémon Stadium). Fast3D aims to draw what the
N64's RSP and RDP draw, and the ports are checked picture by picture against the
[ares](https://ares-emu.net/) emulator. This page lists the places where the fork still draws differently from
the hardware, and whether that is on purpose.

A difference listed here is not a bug to fix. Before changing one, ask: a fix that matches ares is not
automatically wanted (see [Combiner NOISE](#combiner-noise-input)).

## Kept on purpose

### Combiner NOISE input

| | |
| :--- | :--- |
| Status | Kept on purpose (accurate fix rejected, 2026-11-17) |
| Seen in | Stadium Zero: Sleep Powder, Haze and other powder, mist and smoke effects look lighter than on ares; Stadium 2: Sand Attack's sand is denser and brighter |
| Code | `SHADER_NOISE` / `RAND_NOISE` in the shader generators and `random()` in `src/fast/shaders/*` |

The RDP's noise is a 9-bit value, `((rand & 7) << 6) | 0x20`, read as a signed combiner input: 32, 96, ..., 352,
where 288 and 352 wrap to negative values. As the multiplier of a second combiner cycle its mean is close to
0.06, so an effect such as `(PRIM - ENV) * COMBINED + ENV` comes out close to `ENV`. Fast3D's noise is uniform in
[0, 1) with a mean of 0.5, so the same effect is much closer to `PRIM`.

An accurate version for all backends was written
([libultraship#14](https://github.com/team-hippodrome/libultraship/pull/14), with
[plethron#60](https://github.com/team-hippodrome/plethron/pull/60)) and closed: it matched ares but looked worse,
and a setting to choose between the two was not wanted either. Release notes list it as a known difference.

## Differences between backends

### WRAP in the OpenGL shader clamps

| | |
| :--- | :--- |
| Status | Inherited from upstream ([Kenix3/libultraship#1096](https://github.com/Kenix3/libultraship/pull/1096)) |
| Seen in | Stadium 2's arena lines (see below) |
| Code | `#define WRAP` in `src/fast/shaders/*/default.shader.*` |

The RDP's combiner works on 9-bit signed values that wrap around. The Direct3D 11, Metal and Vulkan shaders wrap
`WRAP(x, low, high)` with `mod`, as the hardware does. The OpenGL shader clamps instead. A combine whose result
leaves the range can therefore look different on OpenGL than on the other backends and on the N64.

Wrapping only the multiplier input on OpenGL is not enough: parallel-RDP also reads the final result as a 9-bit
value centred on 0.5 ([-1, -0.5) comes out white, [1.5, 2) black). With the multiplier wrapped and the result
clamped, the white field lines of Stadium 2's Free Battle arena came out black, so the clamp stays until both are
changed together and checked against ares.

### Alpha dither rounding

With `G_AC_DITHER`, OpenGL keeps a pixel when `floor(clamp(noise + alpha, 0, 1))` is 1, while Direct3D 11, Metal
and Vulkan use `round(clamp(noise + alpha - 0.5, 0, 1))`. Neither is the RDP's dither pattern, and the two
patterns differ from each other.

## Differences by design

These are what a PC port is for, and can be turned off where the game offers a setting.

- **Resolution.** Fast3D draws at the window's resolution (or the internal resolution setting), not 320x240.
- **Widescreen.** Texture rectangles are mapped into the 4:3 area and 3D is drawn across the whole window.
  Scissor boxes narrower than the screen are mapped into the 4:3 area as well
  ([libultraship#17](https://github.com/team-hippodrome/libultraship/pull/17)).
- **Frame interpolation.** In-between pictures are made by replaying a frame's display list with interpolated
  matrices. Replays draw nothing into render targets
  ([libultraship#18](https://github.com/team-hippodrome/libultraship/pull/18)).
- **Texture filtering and MSAA.** Bilinear or three-point filtering and multisampling are host settings; the
  RDP's own filter and anti-aliasing are not reproduced exactly.

## Fixed (for reference)

These used to differ and now match ares closely. They are listed so the same symptom is recognised if it comes
back.

- **Shade interpolation and clipping.** The RDP shades linearly across the screen, and the RSP clips triangles at
  the near plane and a guard band before the RDP shades them. Fast3D shaded perspective-correct and did not clip,
  so the Stadium floor by the walls was up to 20 levels brighter
  ([libultraship#15](https://github.com/team-hippodrome/libultraship/pull/15)).
- **Shade alpha and `COMBINED_ALPHA` as colour inputs**, **fill rectangle sampling**, **`TEXRECTFLIP` direction**
  and **odd-row TMEM swap of `LoadBlock`** (libultraship#24 to #29).
- **Fog opacity, two-cycle alpha blending and RGBA16 blends.** The blender's fog and second-cycle alpha now follow
  the RDP, and blends into a 16-bit colour image are rounded to 5 bits per channel with its dither, as the RDP
  stores them (Stadium 2's Substitute smoke). The RGBA16 store needs the shader to read its target, so it
  runs on Metal, and on OpenGL only with `GL_EXT_shader_framebuffer_fetch` (Mesa has it); Direct3D 11, Vulkan and
  OpenGL without the extension still blend at full precision.

## Adding to this page

When a port-versus-ares comparison finds a renderer difference that will not be fixed, add it here with what it
looks like, where it shows, the code involved, and the decision. Pictures (old port, fixed port, ares) stay with
the project that found it, not in this repository.
