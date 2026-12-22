# m00dtool-opencv

OpenCV filters and detectors for [m00d](https://github.com/neue/m00d-tool) as a node pack
(API 1).
The nodes run in a Python worker; OpenCV and NumPy come from [uv](https://docs.astral.sh/uv/),
in an environment of their own, at the versions in `worker/main.py.lock`.

## Nodes

All are under **filters/opencv** in the node menu and in search, not on the toolbar.
Their titles start with `CV`.

| Group | Node | What it does |
|---|---|---|
| blur | **CV Gaussian Blur** | Both ways, or one. In linear light |
| | **CV Box Blur** | 1 to 5 passes |
| | **CV Median Blur** | Removes speckles. Above radius 2 it works at 8-bit precision |
| | **CV Motion Blur** | Along a line, at any angle |
| | **CV Bilateral Filter** | Smooths flat areas, keeps edges |
| detail | **CV NL-Means Denoise** | Luma and colour strength apart |
| | **CV Unsharp Mask** | Amount, radius, threshold |
| | **CV Detail Enhance** | OpenCV's `detailEnhance` |
| | **CV CLAHE** | Local contrast on luma |
| edges | **CV Canny Edges** | Thresholds are parts of a black-to-white step, at any aperture |
| | **CV Gradient Edges** | Sobel, Scharr or Laplacian |
| | **CV Emboss** | Relief lit from an angle, grey or colour |
| morphology | **CV Morphology** | Erode, dilate, open, close, gradient, top hat, black hat |
| threshold | **CV Threshold** | A given level, or Otsu's or the triangle method |
| | **CV Adaptive Threshold** | Against each pixel's surroundings |
| looks | **CV Edge Preserving Smooth** | OpenCV's `edgePreservingFilter` |
| | **CV Stylization** | Watercolour |
| | **CV Pencil Sketch** | Graphite or colour |
| | **CV Kuwahara** | Flat painted strokes |
| color | **CV Color Quantize** | Posterizes to the image's main colours (k-means) |
| | **CV Color Map** | False colour: Viridis, Magma, Turbo, Jet and others |
| repair | **CV Inpaint** | Fills what is white in a mask image (lighter than mid grey, by default) |
| detect | **CV Face Detect** | A mask of the faces, and a face's coordinates as numbers |
| | **CV Cat Face Detect** | The same for cat faces seen from the front |
| | **CV Object Detect** | People, animals, vehicles and everyday things, by name |
| | **CV Text Detect** | Where the lines of text are. It does not read them |
| | **CV Select Object** | Click or box a thing on the node to mask it |
| | **CV Subject Mask** | Removes the background |
| | **CV Find Object** | Finds one picture inside another and lines them up |
| | **CV Read QR** | The text of a QR code, and where it is |
| | **CV Mask Bounds** | Turns a mask into x, y, width and height |
| | **CV Dominant Colors** | The main colours, as colour outputs |

## Detection

All but Dominant Colors give a **mask** (plug it into Mix, Mask or CV Inpaint), and they give
numbers, text or colours to wire into other nodes. Numbers are in full-resolution pixels from the top left, also in a
preview. With nothing to report they have no value, so what they feed uses its own. Where
there are several of something, a number param picks one (0 for all).

Useful chains:

- **Cut out a thing:** wire `x`, `y`, `width`, `height` of Face Detect or Object Detect into
  CV Select Object, and set its **select by** to `Box`.
- **Blur faces:** the image into Mix's `image A`, a blur of it into `image B`, and Face
  Detect's `mask` into `mask`.
- **Crop to a shape:** wire CV Mask Bounds into Crop and turn Crop's "use percentage" off.

None of them is certain. **Do not rely on a detector to anonymise pictures without looking
at the result.**

### CV Face Detect

Outputs `mask`, `boxes` (every face outlined and numbered), `x`, `y`, `width`, `height`
and `count`.

- **model:** `YuNet` (default) is a small network that also finds turned, tilted and
  frame-filling faces. `Frontal alt`, `Frontal` and `Profile` are OpenCV's older Haar
  cascades, which want upright, well-lit faces.
- **confidence** (YuNet): lower it to find more, at the risk of false ones.
- **min size:** faces under this share of the image's short side are ignored. The default
  0.05 is about 54 px at 1080p. For crowds, lower it and raise **detect size**.
- **strictness, scale step, equalize:** Haar models only.

### CV Cat Face Detect

The same outputs. It uses OpenCV's two cat cascades and keeps what both agree on.

- Tilted or side-on heads are often missed, and false boxes are fairly common: raise
  **strictness** to 5 or 8 to cut them, at the cost of some cats.

### CV Object Detect

YOLOX-S, which knows the 80 COCO classes. Outputs `mask`, `boxes`, `x`, `y`, `width`,
`height`, `count` and `label` (the class name of the chosen or largest one).

- **only:** a list such as `person, dog`. An unknown name is an error. It can be wired.
- The largest box can be a false hit, so set **only** when you want one kind of thing.
- The network sees the picture at 640 px, so small things in large pictures are missed.
  One thing can be boxed twice under two classes, such as car and truck.
- Masks are boxes or ellipses, not outlines. For an outline, chain Select Object.

### CV Text Detect

PP-OCRv3 detection. Outputs `mask` (follows each line's slant), `boxes`, `x`, `y`,
`width`, `height` (the upright box of the chosen line, the first for 0) and `count`.
Lines are numbered top to bottom, then left to right.

- **detect size:** 736 finds capitals from about 12 px high in a 1080p frame; 1280 from
  about 8 px. Very large values break up big headlines.
- People, patterns and lamps are sometimes taken for text, even with high confidence.
  Lines with wide gaps can come out in pieces, and tilted pages or columns may be numbered
  out of reading order.

### CV Select Object

EfficientSAM-Ti. **Click** a thing on the node's preview, or **drag** a box around it.
Outputs `mask`, `cutout`, `overlay`, `x`, `y`, `width`, `height`.

- A single click may take only a part (a shirt rather than the person). A box is the
  reliable way to get the whole thing.
- While `x` or `y` is linked, clicking is off; while `width` or `height` is linked,
  dragging is off.
- Each new selection takes 1 to 2 s on an M1 Max. **grow mask**, **feather** and
  **invert** do not run the model again. Edges are clean cuts, so hair is lost.

### CV Subject Mask

The small U²-Net. Outputs `mask`, `cutout`, `x`, `y`, `width`, `height`.

- **cut at:** 0 keeps the soft mask; higher makes a hard edge at that level.
- It works well on one clear subject. Several people, or a close-up filling the frame,
  give partial masks. The network sees 320x320, so fine detail is approximate.

### CV Find Object

Finds the `object` picture inside `image`, also turned, scaled or at an angle. Outputs
`mask`, `boxes`, `aligned` (the object warped into the image), `flattened` (the found
region warped back to the object's shape), `x`, `y`, `width`, `height`, `angle` (wire it
into Transform's rotation), `matches` and `found`.

- The object needs texture and should be roughly flat. Plain logos and 3D things seen from
  another side are likely to fail. Only one instance is found.
- SIFT (default) is the most accurate of the three methods.

### CV Read QR

Outputs `mask`, `boxes`, `text`, `x`, `y`, `width`, `height`, `count`.

- **code:** 0 masks every code and gives the text of the largest; N picks one.
- A code that is located but cannot be read is counted and masked, with no text. Small or
  blurred codes may not be found. Barcodes are not read.
- No built-in m00d node takes text yet; `text` can feed a pack's wired text param.

### CV Mask Bounds

A shape is a group of connected pixels over `threshold`, read from the brightness as shown
or from alpha. Outputs `mask`, `boxes`, `x`, `y`, `width`, `height`, `center_x`,
`center_y`, `area` and `count`. Shapes are numbered largest first. Shapes that touch count
as one.

### CV Dominant Colors

Outputs `swatches` and `color1` to `color5`, which wire into any colour input such as
Solid. Colours that look alike are joined, so you may get fewer than asked, and a small
accent can be left out.

## Models

| File in `models/` | Node | Size | Licence | |
|---|---|---|---|---|
| YuNet | Face Detect | 0.2 MB | MIT | ships with the pack |
| PP-OCRv3 detection | Text Detect | 2.4 MB | Apache 2.0 | ships with the pack |
| u2netp | Subject Mask | 4.6 MB | Apache 2.0 | ships with the pack |
| YOLOX-S | Object Detect | 36 MB | Apache 2.0 | `packs build` |
| EfficientSAM-Ti | Select Object | 48 MB | Apache 2.0 | `packs build` |

Sources and licence texts are in `models/LICENSES.md`.

## Requirements

- m00d, with node pack API 1 **and number, text and colour outputs for pack nodes**
  (see "Numbers, text and colours" in m00d's `docs/EXTERNAL_NODES.md`). An m00d without
  them rejects the manifest, and with it the whole pack.
- `uv` on the `PATH` m00d is started with (`brew install uv`, or see uv's site). On macOS an
  app started from the Dock or Finder may not see Homebrew's folder; start m00d from a
  terminal if a node says `uv not found on PATH`.

## Install

1. Fetch Python, OpenCV and NumPy once (about 50 MB). Without this step, or `packs build`
   below, the first node can fail with `did not answer within 10 s` while they download.
   In this folder:

   ```sh
   uv sync --locked --script worker/main.py
   ```

2. Put the pack where m00d looks. Either point m00d at the folder that **contains** it, which
   also reloads on change:

   ```sh
   m00d --packs-dir /path/to/tool-external-nodes
   ```

   or link it into the settings folder:

   ```sh
   ln -s /path/to/tool-external-nodes/m00dtool-opencv "$HOME/Library/Application Support/m00d/nodes/"
   ```

3. Trust the worker. It is a program that runs with your privileges, so m00d asks first: in
   the console (backtick) type `packs trust m00dtool-opencv`, or in a terminal
   `m00d packs trust m00dtool-opencv` (add `--packs-dir ...` if you use that).

4. For Object Detect and Select Object, download their models (84 MB): `packs build
   m00dtool-opencv` in the console, or `m00d packs build m00dtool-opencv`. It also installs
   the packages of step 1 and trusts the worker. The other nodes work without it.

Changing a Python file under `worker/`, or `main.py.lock`, asks you to trust it again.

The first run after an install takes some seconds more, while the new libraries load.

## How the nodes treat pixels

m00d's images are scene-linear, premultiplied and unbounded.

- **Blurs, morphology and inpaint** work on those values directly, alpha included.
- **Colour filters** work on straight colour in the node's domain (right-click menu; Gamma
  by default) and leave alpha exactly as it was.
- **HDR and negative values** survive smoothing, sharpening and painterly filters. Where
  OpenCV only takes 8 bits, only the filter's change is applied to the image. Edges,
  thresholds, colour maps and pencil sketch make new pictures, mostly in 0 to 1.
- **Sizes in pixels** follow the preview scale. A preview is close to the full render, but
  noise-dependent filters (denoise, sketch, k-means colours) can differ a little.

## Limits

- One request at a time for all the nodes, so a slow one (Select Object, about 2 s) holds
  up the others.
- A very large `detect size` can use several GB of memory.
- Large settings on large images can take 20 s (Bilateral, Morphology, NL-Means), and a
  filter that is already running finishes before the next one starts.

## Files

```
m00d-pack.toml        the manifest: the nodes and their params
worker/main.py        entry point and dependencies (main.py.lock pins them)
worker/m00d_worker.py m00d's worker protocol in Python, to copy into other packs
worker/pixels.py      the pixel contract: domains, alpha, 8-bit round trips
worker/filters/       the filters and detectors, one module per group
worker/box_body.py    draws the preview and table of the nodes that find boxes
worker/select_body.py draws CV Select Object's clickable preview
worker/models.py      the model files and their hashes
worker/fetch_models.py what `packs build` runs
models/               the model files and their licences
icons/                title-bar icons
tests/                see below
```

## Developing

```sh
uv run --script tests/test_filters.py                      # the pixel contract, without m00d
uv run --script tests/test_filters.py --only read-qr       # one node, or several with commas
uv run --script tests/render_all.py --m00d /path/to/m00d   # every node through m00d
```

The tests need the model files (`uv run --script worker/fetch_models.py`).
The second writes `sheet.png`, a picture of every node's result, and says where.

To add a filter: write a function in `worker/filters/` decorated with `@node("my-id")`,
taking a request and returning a `(height, width, 4)` float32 array (or a tuple of them,
one per output), and add a `[[node]]` with that id to the manifest.
Adding nodes or params needs a restart of m00d; a change to the Python
needs `packs trust` and `packs restart m00dtool-opencv`.

