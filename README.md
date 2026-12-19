# LaMa for Subtitld

A [Subtitld](https://subtitld.org) add-on that takes burned-in subtitles, a
logo, a watermark or a thing out of the video, and paints what would be
behind it with LaMa.

It is one of Subtitld's three removal add-ons:

- [OpenCV inpaint](https://github.com/Subtitld/addon-opencv-inpaint) carries
  the colours at the hole's edge into it, in milliseconds a frame: very good
  for thin things (the letters of a subtitle, a wire, a scratch), a smudge on
  a wide area;
- [LaMa](https://github.com/Subtitld/addon-lama) paints what would be behind
  the hole, one frame at a time: wide areas come back as picture, though the
  fill can shimmer a little from frame to frame on a moving shot;
- [ProPainter](https://github.com/Subtitld/addon-propainter) fills the hole
  from the frames around it, along the optical flow: what the camera shows a
  moment earlier or later comes back as it was, and the fill holds still and
  moves with the picture. The slowest by far.

- Runs on the CPU: about a second a frame for a subtitle-sized hole on a
  desktop processor; a long, thin hole is done in several squares.
- Its model (`lama_fp32.onnx`, 208 MB) comes in the archive: nothing is
  downloaded, nothing leaves the computer.
- Linux, macOS, Windows and Haiku. On Haiku it runs on HaikuPorts' Python,
  numpy and ONNX Runtime (`tools/build_haiku.py`).

## How it works

[LaMa](https://github.com/advimman/lama) (Suvorov and others, Samsung AI,
"Resolution-robust Large Mask Inpainting with Fourier Convolutions", WACV
2022) fills a hole in a picture with what would plausibly be there; its
Fourier convolutions see the whole picture at once, so repeating things
(a wall, a fence, leaves) carry on through the hole. The add-on runs the
[Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) export on ONNX
Runtime, at 512 × 512: around the hole it cuts a square twice its size (or,
for a long subtitle line, a row of squares), fills it at 512 and lays the
filled hole back at the frame's own size, so the picture around the hole
keeps all of its detail (`lama_addon/engine.py`).

It uses up to eight threads; `LAMA_THREADS` sets another number.

## Using it

Add a video layer over the shot and give it the **Remove, filled in** effect. Put
its selection over what should go: move and size the layer's region on the
preview, and key it (position, size, rotation) where the thing moves, or give
the layer a mask for an outline that is not a rectangle. Subtitld makes the
layer frame by frame where the selection is on that frame and lays the result
where it was made.

The effect's settings:

- **Take out**: all of the selection, or only the *light letters* or *dark
  letters* in it, with their outline: for burned-in subtitles and captions,
  the picture between the letters stays as it is. Only strokes as thin as a
  letter's count, so a light wall or sky behind the text stays too.
- **Grow by**: pixels the hole grows around what is taken out, for a soft
  edge, a shadow or compression around it.

## Protocol

It serves `video.patch` with one effect, `remove`, declared
`"selection": true`. Subtitld sends:

    {effect, frames_path, mask_path, frames_rect: [x, y, w, h], start_frame,
     end_frame, fps, width, height, region, output_dir, options}

`frames_path` is a lossless FFV1 video of the area `frames_rect` of the
picture; `mask_path` a grey FFV1 video of the same area, white where the
selection is on each frame. (Without `mask_path`, `region` is the selection
on every frame.) The add-on answers with progress, then a result,
`{manifest: output_dir/patches.json}`, which lists one PNG a frame:
`{patches: [{frame, x, y, w, h, file}]}`, the filled picture over the hole
and clear elsewhere, in picture pixels. `removal.py`, which reads the request
and writes the patches, is the same file in the three removal add-ons
([OpenCV inpaint](https://github.com/Subtitld/addon-opencv-inpaint),
[LaMa](https://github.com/Subtitld/addon-lama),
[ProPainter](https://github.com/Subtitld/addon-propainter)).

## Building

    pip install -c constraints.txt -e '.[dev]'
    python tools/fetch_models.py   # the model, pinned by revision and sha256
    pytest

The release archives are frozen with PyInstaller:

    tools/build_linux.sh   # Linux, in an AlmaLinux 8 container (glibc 2.28)

macOS and Windows build in `.github/workflows/release.yml`, which also packs
the Haiku archive (`tools/build_haiku.py`).

## Licence

GPL-3.0-or-later. Each archive carries `THIRD_PARTY_LICENSES/` with the
licence of everything in it (ONNX Runtime MIT, numpy BSD, CPython PSF, and
the LaMa model, Apache-2.0, trained on Places365). The add-on's complete
source is attached to each release.
