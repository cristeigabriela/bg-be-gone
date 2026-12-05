<p align="center">
  <img src="data/io.github.cristeigabriela.BgBeGone.png" alt="bg-be-gone logo" width="120">
</p>

<h1 align="center">bg-be-gone</h1>

<p align="center">
<b>A desktop app that cuts or blurs the background out of your images, or splits them into objects you pick, entirely on your own machine.</b>
</p>

<p align="center">
Your pictures do not get sent anywhere, are not used for AI/ML training, and do not get unprompted mustaches. Much effort is put into making this as accessible as possible.
</p>

<p align="center">
  <a href="../../releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/cristeigabriela/bg-be-gone?label=release"></a>
  <img alt="Windows 11" src="https://img.shields.io/badge/Windows-11-0078D4?logo=windows11&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/Linux-x86__64-333333?logo=linux&logoColor=white">
  <img alt="GPU: NVIDIA, AMD, DirectX 12" src="https://img.shields.io/badge/GPU-NVIDIA%20%C2%B7%20AMD%20%C2%B7%20DirectX%2012-6741d9">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-1971c2"></a>
</p>

<table>
<tr>
<td width="50%" align="center" valign="top">
<img src="media/single.png" alt="Single: the background removed from one image" width="100%">
<br><b>Single</b>
<br><sub>Cuts the subject out of a still, an animated GIF or WebP.</sub>
</td>
<td width="50%" align="center" valign="top">
<img src="media/segment.png" alt="Segment after Find all objects: the character and two clusters of leaves kept on Source, Result showing only them, and the Objects panel on the right with their eyes open. Art by froggercube (Bluesky)." width="100%">
<br><b>Segment</b>
<br><sub>Finds every object, and you keep the ones you want.</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<img src="media/batch.png" alt="The Batch page: a grid of eight fan-art tiles of Suletta and Miorine, four of them flipped to show their cut-outs. Art, tile by tile from top left: soichi, 河川敷 (tatamintatamin), DAiN, chisi (diezmil10000), SuperSonicSoda, Guin, 山田一族。 (yamada_doujin) and JAZZ JACK." width="100%">
<br><b>Batch</b>
<br><sub>A whole folder in one go, while you make tea.</sub>
</td>
<td width="50%" align="center" valign="top">
<img src="media/segment-shimmer.gif" alt="Find all objects scanning a drawing with a soft shimmer, then revealing the objects it found. Art by froggercube (Bluesky)." width="100%">
<br><b>Find all objects</b>
<br><sub>The scan, in motion.</sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<img src="media/edge-quality-hair.png" alt="A photo of light, curly hair over black, Off beside Finest. At Off the edge is a soft, blotchy outline that cuts the loose strands off; at Finest the single strands stand clear against the black." width="100%">
<br><b>Edge quality</b>
<br><sub>Hair, Off beside Finest: the loose strands come back.</sub>
</td>
<td width="50%" align="center" valign="top">
<img src="media/edge-quality-drawing-dain.png" alt="A drawing of Suletta's red hair over black, Off beside Finest. At Off a white halo of paper rings the hair and its loose strands; at Finest the strands meet the black cleanly. Art by DAiN (@whoisdain), https://x.com/whoisdain/status/2096504248163000516" width="100%">
<br><b>Drawings too</b>
<br><sub>Off beside Finest: no white halo from the paper.</sub>
</td>
</tr>
</table>

## What it does

- **Single** cuts the subject out of one image. Keep it transparent, blur what was behind it, or put it on a color.
- **Batch** does the same to a whole folder. Nothing is ever overwritten, and one bad file doesn't stop the run.
- **Segment** finds the objects in a picture, and you keep only what you want. Click, drag a box, paint in, paint out.
- **Edge quality** works the edge again where the model was unsure, for hair, fur and soft outlines. Hold `\` to compare it with the model's own.

Under the hood it's [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) for backgrounds and Meta's [SAM 2.1](https://github.com/facebookresearch/sam2) for objects.

## Install

Everything is on the [releases page](../../releases/latest), with a `SHA256SUMS` file to check it against.

### Windows 11

1. Download `bg-be-gone-<version>-win64-setup.exe`.
2. Run it. SmartScreen will clutch its pearls, because the app isn't signed yet: choose *More info*, then *Run anyway*.
3. Open **bg-be-gone** from the Start Menu.

From then on, bg-be-gone updates itself: it says when a new version is out, and **Update Now** installs it when you close bg-be-gone.

Setup offers a faster engine (PyTorch) when it finds an AMD or NVIDIA card it knows. Saying yes is usually worth it. Without it, bg-be-gone runs on any DirectX 12 GPU, or the CPU.

PyTorch doesn't run on NVIDIA's GTX 900 and GTX 10 cards. On those, `bg-be-gone-<version>-cuda-win64-setup.exe` runs the models on CUDA instead.

**[Install on Windows →](../../wiki/Install-on-Windows)** for the CUDA build, and building from source.

### Linux

```sh
curl -fsSL https://raw.githubusercontent.com/cristeigabriela/bg-be-gone/main/get.sh | sh
```

It downloads the AppImage, checks it against `SHA256SUMS`, puts it in `~/Applications`, and sets it up: a menu entry, GPU support for your card, and the first model. From then on, bg-be-gone updates itself.

Or download `bg-be-gone-<version>-x86_64.AppImage` yourself, `chmod +x` it, and run it. Its first start offers the same setup.

**[Install on Linux →](../../wiki/Install-on-Linux)** for what setup adds for each GPU, and installing from source.

> [!NOTE]
> The first run downloads its model: about 1 GB for backgrounds, and 110 to 770 MB for Segment, sized to your GPU. After that, everything works offline.

## Your GPU

bg-be-gone uses your GPU when it can, and the CPU when it can't. The footer always names the device a run actually used, so a CPU result never poses as a GPU one.

If the GPU runs out of memory, that image falls back to the CPU instead of failing.

**[GPU support →](../../wiki/GPU-support)** for engines, precision, and why bg-be-gone never pretends your AMD card is a different one.

## Learn more

| Page | What's there |
| --- | --- |
| [Using bg-be-gone](../../wiki/Using-bg-be-gone) | The three pages, saving, and what every button does. |
| [Hotkeys](../../wiki/Hotkeys) | Every shortcut, shown in the moment it matters. |
| [Edge quality](../../wiki/Edge-quality) | Off, Soft, Refined and Finest, what each costs, and Compare. |
| [Where things live](../../wiki/Where-things-live) | Models, settings, the log, and what to do when something breaks. |

## Credits

- Background removal by [rembg](https://github.com/danielgatis/rembg) and [BiRefNet](https://github.com/ZhengPeng7/BiRefNet).
- Anime and illustrations, on PyTorch, by [ToonOut](https://huggingface.co/joelseytre/toonout) (MIT), BiRefNet fine-tuned on anime.
- Object segmentation by Meta's [Segment Anything / SAM 2.1](https://github.com/facebookresearch/sam2) and [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) (Apache-2.0), through ONNX exports, or on PyTorch from their own code and checkpoints. See [NOTICE](NOTICE) for model and library attribution.
- Edge quality's Refined and Finest by [ViTMatte](https://github.com/hustvl/ViTMatte) (MIT), with its model code ported from [Hugging Face transformers](https://github.com/huggingface/transformers) (Apache-2.0). Refined runs ViTMatte Small trained on Distinctions-646. Finest runs ViTMatte Base trained on Composition-1k, and its weights are for non-commercial use only. Soft by [pymatting](https://github.com/pymatting/pymatting) (MIT).
- The app icon uses the rabbit from [Fluent Emoji](https://github.com/microsoft/fluentui-emoji) (MIT).

## License

[MIT](LICENSE)
