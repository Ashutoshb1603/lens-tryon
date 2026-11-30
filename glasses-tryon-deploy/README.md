# Glasses Try-On

Real-time virtual glasses try-on that runs entirely in the browser: no server, no upload, no GPU needed.
Pick a frame (or upload your own product picture) and see it on your face on the live camera or on a photo.

![App](docs/ui.jpg)

## Run

```bash
python3 -m http.server 8765
# open http://localhost:8765/
```

It has to be served over http(s); opening `index.html` from `file://` does not work (ES modules, camera).
Everything it needs (three.js, MediaPipe tasks-vision, the models) is in `vendor/` and `models/`, with CDN fallbacks.
Add `?delegate=CPU` or `?delegate=GPU` to force the MediaPipe delegate; by default it picks CPU on software-rendered machines.

## Ready-made frame models

The twelve built-in frames are ready-made 3D models (glTF; two CC0, ten CC BY 4.0; sources and credits in `models/glasses/CREDITS.md`), loaded by `models.js`. Their temple arms are re-aimed at the ears and their lenses use the app's tint and reflection layers. Their frame colour is fixed by their textures.

## What it does

- **3D frames, not pictures.** Twelve built-in frames (nine optical, three sunglasses) are ready-made 3D models in millimetres, with rims, bridge, nose pads, hinges, and temple arms that run back to the ears.
- **Tracked 3D head.** MediaPipe Face Landmarker gives 478 landmarks and a head rotation; the head is placed in a perspective camera at metric scale, One-Euro filtered on the live camera.
- **Occlusion.** The tracked face is drawn as an invisible depth mask, so the arms and the far lens go behind the head and nose when you turn. Arms also fade out behind the ear and under hair that covers the ear (selfie segmentation).
- **Lenses.** Clear lenses with a faint reflection, or tinted/gradient lenses that darken what is behind them while the eyes stay visible.
- **Shadow.** The frame casts a soft shadow onto the face mesh from the side the light in the picture comes from.
- **Camera matching.** Brightness, colour cast, black/white levels, softness, grain and motion blur are measured from the picture and applied to the glasses, so they are not cleaner than the frame around them.
- **Your own glasses.** Upload a front-on product photo: the background is removed, the lenses are found and made see-through, and the cut-out sits on a face-curved sheet with real 3D arms in the frame's colour.
- **Controls.** Size, height on nose, left/right, distance, tilt, rotate (or drag / scroll on the picture), lens darkness, shadow, reflections, brightness, softness matching, before/after split, hold to compare, snapshot.

## Screenshots

![Faces](docs/faces.jpg)
![Turned](docs/turned.jpg)
![Uploaded product pictures](docs/custom.jpg)
![Simulated moving camera](docs/camera.jpg)

## What still looks fake

- **Far turns (beyond about 40°).** The tracker's mesh flattens, so the glasses fall back on average head measurements; fit and the cut of the far lens behind the nose get rough.
- **Ears are guessed.** The tracker has no ear landmarks, so the arm ends at an estimated ear position and fades out rather than hooking behind a real ear.
- **Hands and loose hair in front of the glasses** are not detected; the glasses draw over them.
- **Shadow is subtle and generic.** It comes from one estimated light direction, not from the real lighting, and there is no shadow from the lenses or a caustic from clear lenses.
- **Reflections are a studio environment,** not the room you are in. Lenses do not refract (no magnification or shifted face edge as with real prescriptions).
- **Uploaded glasses are a flat cut-out** on a curved sheet with generic arms; seen from the side they have no real thickness, and lens detection needs a plain background and a front-on shot.
- **Head size is assumed** (average face width), so the frame is "one size" until you use the Size slider.
- **You must take off your own glasses;** existing glasses are not removed.

## Tests done

Uploaded photos of men and women with different skin tones, frontal and turned both ways, and a simulated moving camera
(`getUserMedia` replaced by a canvas `captureStream()` of face photos that pans, zooms and rolls), on a CPU-only VM
(10–17 fps there with software WebGL).

## Files

- `index.html` – page and styles
- `app.js` – tracking, pose, rendering, camera matching, uploads, UI
- `models.js` – loads the GLB frame models
- `frames.js` – lens materials, and the generic arms used for an uploaded product image
- `vendor/`, `models/` – three.js, MediaPipe tasks-vision and models (local copies)
