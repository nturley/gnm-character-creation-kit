# Handoff: read this first

Goal: a repeatable way to make photorealistic, controllable 3D heads in Blender from AI-generated images, on the owner's own computer. One character (`characters/example`, an invented AI-generated woman) was finished by hand-run scripts in a cloud session. This repo repackages that work for reuse.

## Strategy

Image and video generators make the artistic decisions: the face, skin, materials and styling. We transfer those decisions into a Blender character once. After that, camera, light, pose and expression are numbers, so stills and video are repeatable and the character doesn't drift the way she does when each shot is prompted from a generator.

What follows from that:

- Prefer transferring from generated images over modelling or painting by hand. GNM's parameters should cover most shape changes, so hand edits in Blender should be rare. `character.blend` is a build output: a hand edit there is lost on the next build.
- An image mixes light, colour and material. Separate them: shadows and highlights left in a texture make relighting wrong.
- Matching the source images is only the first check. The real test is whether she still looks right under lighting and angles the generator never showed.
- Each part (shape, skin, eyes, hair) is exported as its own file and assembled at render time, so parts can be worked on separately once the shape they depend on is approved.

- **Likeness comes first.** The owner cares most that she is recognisably the same person: eyes, nose, mouth, brows, jaw and their spacing. Be strict there. Hair and bun placement only has to be believable, so don't spend time on small errors in it.
- Prefer fixed scripts. When a person or an LLM catches a mistake, fix the script and add a check that stops the run next time. The aim is that the owner is asked twice per character: to approve the source images, and to approve the result.

Later, not started or tested: animation (idea: fit GNM to each frame of a generated performance and transfer only the motion), body (GNM has a preview body model, but no released model that fits it to photos; its face parameters differ from the head model's, so the neck join needs solving first), and clothing (not in GNM).

## State

| Part | State |
|---|---|
| `reference/original_scripts/` | **Proven.** Exactly what made `reference/target_result.jpg`. Hard-coded `/home/claude/work/` paths and values for this one face. |
| `pipeline/`, `kit.py run` | **Works.** On 2026-12-27 it rebuilt the example from start to finish; the renders match `reference/target_result.jpg` to about 0.5% average brightness, using automatic values for hair thickness, bun, brow limit and nostrils. That was with lens 2.2; the example now uses 4.0 and closed lips, so it no longer matches the target exactly. A second face (a weathered man, short hair) has also run from start to finish; brows, forehead sides and hair fade still need work. |
| `tools/remote.py`, `remote_setup.sh` | Work. Picking a job back up after a lost connection is untested. Nothing stops two characters running at once, which would not fit in the server's memory. |
| `tools/likeness.py` | Works. Noise is about 0.1 mm. On the example, the last change (closed lips + new skin outline) lost the side view's gain from the new lens (0.96 to 1.12 mm); cause not found yet. |
| `tools/eye_grid.py`, `measure.py`, `check_images.py` | Never run. |
| `tools/generate_images.py` | Works: made 6 images (3:4, 2K) with `gemini-nano-banana-2.1`. |

When a pipeline file misbehaves, diff it against its original before inventing a fix.

## Next steps

1. Done: development is on a Windows 11 laptop (4 cores, integrated Radeon, 7 GB RAM, little free disk). Slow stages run on a Linux server, CPU only. See "Two computers".
2. Done on the server: `kit.py setup` passes.
3. Done: the example's shape was approved by the owner.
4. Done: the full run reproduces the target. Known flaws are listed below and came with the method.
5. Done: `generate` works.
6. Second character: made, not yet approved. Next: brow density and colour from the image, wrinkles at the forehead sides, thinner hair where it fades. Then find what cost the example's side view.

Timings on the server (i7-4790K, CPU only): fit about 14 min on one core before the thread fix, shape 2.5, skin 4 with its check render, hair 2, final renders just over 2 min per view. First run also downloads 3.5 GB of models.

## Two computers

The laptop holds the real copy of the code, images and settings. Edit and commit there. The server is a render helper with more memory and disk; its copy of the code is overwritten on every remote command, so never edit it there.

- `kit.py run NAME --remote` (also `preview`, `check`, `eyegrid`, `measure`) sends changes, runs there and fetches `out/`. Bulky `work/` files and the GNM models stay on the server; `kit.py remote fetch NAME --all` copies `work/` too.
- The job survives a dropped connection. Give the same command again to follow it. `kit.py remote status` and `stop NAME` manage it.
- Its address is in `.remote.json`, which is git-ignored because this repo is public. Don't write it anywhere tracked.
- The server also runs home services, so jobs run at the lowest priority with a memory limit. Keep both.

## Pipeline

`kit.py` runs each script from `characters/NAME/work`, with `KIT_CHARACTER` pointing at `character.json`. Results go to `characters/NAME/out`; both folders are git-ignored. Full output is in `work/log.txt`.

| Stage | Scripts (original name) | Produces |
|---|---|---|
| fit | prepare_images (prep), fit_head (fitlib + f + dump) | `fr/*.png` at 1728x2304, `all.npz`, `canon.npy`, `quv.npy` |
| shape | shape_render (clay), shape_compare (comp), shape_refine (refine2), lips_close (new: shuts a mouth the fit left slightly open), shape_apply (apply), eyelids (lids) | `d3.npy`, `shape_v2.npz`, `dl.npy`, `shape_v3.npz` |
| skin | skin_light (light), skin_project (tex), skin_merge (m1b), skin_clean (m2b), skin_maps (maps), skin_adjust (post), lash_clean (lashclean), eye_texture (eyetex) | `skin_stage1..3.png`, bump/shine maps, `plug.npy`, `eye_color.png` |
| hair | hair_measure (hprep), hair_grow (hgrow), skin_under_hair (htex), skin_detail (detail), test render, skin_match (corr) | `hair.npz`, `skin_stage5.png`, final `skin_color.png` |
| render | render (rend8, loads scene_eyes and scene_hair), finish | portraits, comparison, `character.blend` |

`geometry.py` (cm) is shared by nearly everything. It loads `shape_v3` plus lid offsets, or `shape_v2` alone when `KIT_SHAPE=refined`, which is needed before the lids are done. The original intermediate files were called `stage4_color.png`, `skin_noeyes.png` and `skin_eyes.png`; they are now `skin_stage1/2/3.png`. Check that chain of file names first if the skin or hair stage fails.

Work in stages and **show the owner a comparison image at each one**: shape (eyes visible), skin, eyes, hair. They approve before you go on.

## Input images

- Front, true side with **the nose pointing left**, and a three-quarter view (still or orbit video). Same person, lens and distance.
- 3:4, 85mm look, camera 2 m away, flat shadowless light, visible pores, "do not beautify".
- Hair style is `hair.style` in `character.json`: `bun` (slicked back, the original), `short` (cropped; set `length_top_mm`, `length_sides_mm`, `comb`: back, forward, left or right) or `bald`. `short` has been checked on the example head only, `bald` only builds. Longer loose hair, beards, and light or gray hair are not supported: hair is found in the images by being dark. For the bun, in the front view the bun must be hidden; for the example it was removed with an image edit: "remove the bun, change nothing else". `generate` does not do this edit yet.
- Prompts are in `tools/generate_images.py`. Text-only generation of each view drifts, so later views are given the front image as a reference.
- Orbit video prompt that worked in outline: the same person perfectly still, eyes open and mouth closed, camera moving slowly and steadily from front to side profile, flat even light, no zoom. Early against late frames drifted about 1.3 mm on average, which is acceptable.

### Gemini
The key is in `~/.config/gemini/key` on the laptop, outside this repo (`GEMINI_API_KEY` overrides it). Never print it, copy it into the repo or send it to the server. Ask before spending: images are billed to the owner. The script's call (`client.interactions.create`, model `gemini-nano-banana-2.1`, 3:4, 2K) works as written.

## Settings that need judgement per face (`character.json`)

- `eyes.image_left / image_right`: traced lid edges in full-image pixels. GNM landmarks contain no lid edges, so they can't be detected from those. Run `kit.py eyegrid NAME`, read the grid picture, type in the points, run it again to check the overlay. With no trace, lids stay where GNM put them (1-1.5 mm too high on the example).
- `eyes.gaze_up_degrees`: the example needed 4.
- `skin.tone_*_rgb`: gains to match image colour. Use `kit.py measure`.
- `skin.detail / blotches / bumps`: real pores and lines restored from the images. The owner's main complaint was skin that looked too smooth.
- `skin.wrinkles` (0 = none, about 1.8 for a weathered face; also set `material.meso` to 1.0 so the relief map can hold deep creases): gives real depth to dark marks that run along a line. Freckles and stubble are ignored. `skin.nose_shadow` (0-1) lifts shadow baked into the sides of the nose.
- `light.window_* / glint_*`: angles of the eye reflection and skin glint.
- Optional overrides if the automatic values fail: `hair.bun_px` (example: [1416, 771]), `eyes.brow_bottom_px` (example: 750), `hair.thickness_front_mm`, `hair.thickness_side_mm` as [angle, mm] pairs (example values are the tables in `original_scripts/hgrow.py`).
- Original nostril pixels in the front view: (815,1020) and (903,1020). `skin_maps.py` now looks for them itself.
- Original video frames: 75, 90, 105, 120, 135, 150, 165, 185, 210 of 240, with 120 as the three-quarter view.

## Lessons (each cost time)

- **Lens:** GNM's fitter keeps the focal length it starts with. A lens that is too short makes the face too long from the front and too short from the side. 4.0 x image size is best (tested 1.6 to 9 with `kit.py lenstest`); it puts the camera about 2 m away, which is what the image prompts ask for. The original used 2.2.
- **Memory:** GNM's landmark and GMR models don't fit in 7 GB together. Run them in separate processes.
- **Landmark error hides shape errors.** Compare outlines. GNM alone made the chin too small and the underside sag. Depth should come from the side view, not the front.
- Moving only the midline makes a pointed chin. Spread corrections sideways.
- Judge the shape with the eyes showing, or misplaced lids go unnoticed.
- Coordinates: GNM camera is x right, y down, z forward; multiply by [1,-1,-1] for Blender. Set the Blender camera `sensor_fit='HORIZONTAL'`. +x in the head's own frame is her left, image right.
- SSS: Random Walk (Skin), weight 1, scale 0.004 m, radius (1, .35, .2). At 16 mm she looks waxy. Always check with a backlight.
- Too much bump or shine reads as leather. The skin glint light is linked only to the head, the window light only to the eyes.
- Without a little ambient light (0.035) shadows are too dark. Exposure 3.0-3.5.
- Eyes need separate layers: eyeball, cornea (IOR 1.376), wet film, tear line, lashes.
- Don't name a pipeline file after a Blender module (`gpu`, `bmesh`, `mathutils`...): Blender's built-in wins the import.
- `cv2.remap` has a size limit; big maps use scipy's `map_coordinates`.
- Use low-resolution previews without SSS (`kit.py preview`) to iterate, and the full render only at the end.

## Known flaws in the example

Scalloped front hair outline, flat black hair, few nape curls; skin a bit warm and contrasty; gray patches near temples and hairline; a leftover texture patch above the outer brow in three-quarter view; forehead texture about 20% weaker than the image; model ends below the neck; some shadow correction baked into the colour; not rigged for animation.

## Rules

- Don't commit keys, GNM model files, `.blend` files or character `work`/`out` folders. This repo is public.
- `reference/` is read-only history. Delete it once the pipeline reproduces the target.
