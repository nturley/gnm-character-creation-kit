# Handoff: read this first

Goal: a repeatable way to make photorealistic, controllable 3D heads in Blender from AI-generated images, on the owner's own computer. One character (`characters/example`, an invented AI-generated woman) was finished by hand-run scripts in a cloud session. This repo repackages that work for reuse.

## State

| Part | State |
|---|---|
| `reference/original_scripts/` | **Proven.** Exactly what made `reference/target_result.jpg`. Hard-coded `/home/claude/work/` paths and values for this one face. |
| `pipeline/` | Copied from the originals by a text-rewriting script, then given relative paths and settings. All files parse. Only `prepare_images.py` has run. Expect some breakage. |
| `kit.py`, `tools/setup_check.py` | New. `setup` compiled the rasteriser on Linux. The stage runner has only run its first command. |
| `pipeline/gpu.py`, `fit_head.py`, `shape_apply.py`, `tools/eye_grid.py`, `measure.py`, `check_images.py` | New, never run. |
| `tools/generate_images.py` | New, never run. No Gemini call has been made. |

When a pipeline file misbehaves, diff it against its original before inventing a fix.

## Next steps

1. Ask the owner for their operating system and GPU model (not known yet).
2. `python kit.py setup`, and fix what it reports.
3. `python kit.py run example --to shape`. Compare `out/check_2_shape.jpg` with the source images.
4. `python kit.py run example`. Compare with `reference/target_result.jpg`. It should look about the same, not pixel-identical: the example now uses evenly spaced video frames, automatic hair thickness, brow limit, bun position and nostril positions where the original used hand-set ones.
5. Test `generate` with a small count, after confirming the API details below.
6. Make a second character. That is the real test of the automatic values.

Original timings on 2 CPU cores: fitting 11 views 10+ min; finished renders with SSS 3-9 min per view. A GPU should mostly help the renders.

## Pipeline

`kit.py` runs each script from `characters/NAME/work`, with `KIT_CHARACTER` pointing at `character.json`. Results go to `characters/NAME/out`; both folders are git-ignored. Full output is in `work/log.txt`.

| Stage | Scripts (original name) | Produces |
|---|---|---|
| fit | prepare_images (prep), fit_head (fitlib + f + dump) | `fr/*.png` at 1728x2304, `all.npz`, `canon.npy`, `quv.npy` |
| shape | shape_render (clay), shape_compare (comp), shape_refine (refine2), shape_apply (apply), eyelids (lids) | `d3.npy`, `shape_v2.npz`, `dl.npy`, `shape_v3.npz` |
| skin | skin_light (light), skin_project (tex), skin_merge (m1b), skin_clean (m2b), skin_maps (maps), skin_adjust (post), lash_clean (lashclean), eye_texture (eyetex) | `skin_stage1..3.png`, bump/shine maps, `plug.npy`, `eye_color.png` |
| hair | hair_measure (hprep), hair_grow (hgrow), skin_under_hair (htex), skin_detail (detail), test render, skin_match (corr) | `hair.npz`, `skin_stage5.png`, final `skin_color.png` |
| render | render (rend8, loads scene_eyes and scene_hair), finish | portraits, comparison, `character.blend` |

`geometry.py` (cm) is shared by nearly everything. It loads `shape_v3` plus lid offsets, or `shape_v2` alone when `KIT_SHAPE=refined`, which is needed before the lids are done. The original intermediate files were called `stage4_color.png`, `skin_noeyes.png` and `skin_eyes.png`; they are now `skin_stage1/2/3.png`. Check that chain of file names first if the skin or hair stage fails.

Work in stages and **show the owner a comparison image at each one**: shape (eyes visible), skin, eyes, hair. They approve before you go on.

## Input images

- Front, true side with **the nose pointing left**, and a three-quarter view (still or orbit video). Same person, lens and distance.
- 3:4, 85mm look, camera 2 m away, flat shadowless light, visible pores, "do not beautify".
- Hair slicked back into a small high bun. This is the only hairstyle supported. In the front view the bun must be hidden; for the example it was removed with an image edit: "remove the bun, change nothing else". `generate` does not do this edit yet.
- Prompts are in `tools/generate_images.py`. Text-only generation of each view drifts, so later views are given the front image as a reference.
- Orbit video prompt that worked in outline: the same person perfectly still, eyes open and mouth closed, camera moving slowly and steadily from front to side profile, flat even light, no zoom. Early against late frames drifted about 1.3 mm on average, which is acceptable.

### Gemini
Key comes from `GEMINI_API_KEY` only. Never print it, write it to a file or commit it. Ask before spending: images are billed to the owner. The script's call (`client.interactions.create`, model `gemini-nano-banana-2.1`, 3:4, 2K) was written from a partly read copy of Google's docs. Confirm the model name, 3:4 support and response fields before the first run.

## Settings that need judgement per face (`character.json`)

- `eyes.image_left / image_right`: traced lid edges in full-image pixels. GNM landmarks contain no lid edges, so they can't be detected from those. Run `kit.py eyegrid NAME`, read the grid picture, type in the points, run it again to check the overlay. With no trace, lids stay where GNM put them (1-1.5 mm too high on the example).
- `eyes.gaze_up_degrees`: the example needed 4.
- `skin.tone_*_rgb`: gains to match image colour. Use `kit.py measure`.
- `skin.detail / blotches / bumps`: real pores and lines restored from the images. The owner's main complaint was skin that looked too smooth.
- `light.window_* / glint_*`: angles of the eye reflection and skin glint.
- Optional overrides if the automatic values fail: `hair.bun_px` (example: [1416, 771]), `eyes.brow_bottom_px` (example: 750), `hair.thickness_front_mm`, `hair.thickness_side_mm` as [angle, mm] pairs (example values are the tables in `original_scripts/hgrow.py`).
- Original nostril pixels in the front view: (815,1020) and (903,1020). `skin_maps.py` now looks for them itself.
- Original video frames: 75, 90, 105, 120, 135, 150, 165, 185, 210 of 240, with 120 as the three-quarter view.

## Lessons (each cost time)

- **Lens:** GNM's fitter keeps the focal length it starts with. The default (1.0 x image size) was the worst; 2.2 x was best.
- **Memory:** GNM's landmark and GMR models don't fit in 7 GB together. Run them in separate processes.
- **Landmark error hides shape errors.** Compare outlines. GNM alone made the chin too small and the underside sag. Depth should come from the side view, not the front.
- Moving only the midline makes a pointed chin. Spread corrections sideways.
- Judge the shape with the eyes showing, or misplaced lids go unnoticed.
- Coordinates: GNM camera is x right, y down, z forward; multiply by [1,-1,-1] for Blender. Set the Blender camera `sensor_fit='HORIZONTAL'`. +x in the head's own frame is her left, image right.
- SSS: Random Walk (Skin), weight 1, scale 0.004 m, radius (1, .35, .2). At 16 mm she looks waxy. Always check with a backlight.
- Too much bump or shine reads as leather. The skin glint light is linked only to the head, the window light only to the eyes.
- Without a little ambient light (0.035) shadows are too dark. Exposure 3.0-3.5.
- Eyes need separate layers: eyeball, cornea (IOR 1.376), wet film, tear line, lashes.
- `cv2.remap` has a size limit; big maps use scipy's `map_coordinates`.
- Use low-resolution previews without SSS (`kit.py preview`) to iterate, and the full render only at the end.

## Known flaws in the example

Scalloped front hair outline, flat black hair, few nape curls; skin a bit warm and contrasty; gray patches near temples and hairline; a leftover texture patch above the outer brow in three-quarter view; forehead texture about 20% weaker than the image; model ends below the neck; some shadow correction baked into the colour; not rigged for animation.

## Rules

- Don't commit keys, GNM model files, `.blend` files or character `work`/`out` folders. This repo is public.
- `reference/` is read-only history. Delete it once the pipeline reproduces the target.
