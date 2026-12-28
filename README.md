# scrollread

**Looks for ink on every winding of an unrolled Herculaneum scroll, in one run, on one graphics card.**

Programs can now unroll whole scrolls. [sheetwalk](https://github.com/musicowololo-source/sheetwalk) has done it for 21
of them: 2,278 windings, 23.3 m² of papyrus. All 13 scrolls of the 2027 Grand Prize are among them. The next step is to
look for ink on all of it. scrollread does this for a scroll in 6 to 68 minutes, for less than a dollar of rented
computer time. It makes maps of the ink. Whether they show text, people have to judge. You get

- **the ink on every winding**: pictures turned the way the text is read, TIFFs that fit the tifxyz surfaces, and an ink
  volume that VC3D shows over the scan,
- **the whole scroll in one picture**, as it would lie unrolled,
- **where to look**: the places that look most like writing, best first, and a control that tells how far to trust them.

It also takes single surfaces and those that people have traced, and it carries surfaces over to the scans that the
Vesuvius Challenge has re-processed or made anew in December 2026.

![The title of PHerc. 139 as it was published and in the reading of the whole scroll](docs/title.png)

*Near the inner end of PHerc. 139 stands its title, [Φιλοδή]μου περὶ θεῶν η, "Philodemus, On Gods, book 8". The Vesuvius
Challenge has published it. Above, the picture from the open bucket. Below, the same points of the scan in scrollread's
reading of the whole scroll. The windings are sheetwalk's, found without anything traced by hand; to compare, they are
shown on the surface of the published segment. Both networks were trained on other parts of this scroll; there is no
published label for this place.*

![All of PHerc. 139, unrolled and read](docs/whole.jpg)

*The same scroll from its outermost to its innermost winding: 9.7 m of papyrus, unrolled by sheetwalk, read and laid out
by scrollread. The fine dark lines are lines of Greek; at this size they show the columns but no words. A computer
rented for $0.46 an hour read it in 33 minutes.*

## New in 0.1.1

* PHerc. 125 and 1218 bring the catalog to 21 scrolls. The detector weights are unchanged.
* [Optional CPU acceleration](HARDWARE.md#cpu) speeds up the two default readers and CT sampling.
  In four timed local reads of three PHerc. 211 regions the saved map tiles were byte-identical and total time
  fell from 241.21 to 95.76 seconds on one Ryzen 9 5900XT.
* [Windows DirectML](HARDWARE.md#windows-directml) runs inference on compatible GPUs with one or eight spatial
  views. The eight-view mode is experimental. It changes the predictions. Start each configuration in a new folder.

## Try it

For the standard GPU workflow you need Python 3.12 or later (3.10 and 3.11 will do for the scans from before December 2026) and a graphics card with
24 GB of memory; with `--cubes 1000 --batch 2` 16 GB are enough. First install PyTorch for your card, see
[pytorch.org](https://pytorch.org/get-started/locally/). On Windows `pip` would otherwise bring one that knows no card.

```sh
pip install git+https://github.com/phantom755/scrollread

scrollread get PHercParis4 data
scrollread read PHercParis4 data/PHercParis4/windings p4 --models data/models --windings 24 26 --heights 13500 16000 --slow
scrollread draw p4 pictures --every 4
```

![Six lines of Greek on one winding of PHerc. Paris 4](docs/start.png)

*Published text on winding 25 of PHerc. Paris 4, from a place that both networks were trained on. The winding was laid
out by a program, the ink was read by these commands. On a home computer with a Radeon RX 7900 XTX `read` took three and
a half minutes; for two and a half of them it waited for the scan.*

`get` brings two open ink detectors and the windings from sheetwalk's release, 0.9 GB in all. `read` fetches the scan
while it reads, 2.7 GB for this example. **Without `--windings` and `--heights` it reads the whole scroll, and that
means 35 to 614 GB of downloads** (226 GB for PHerc. 139); at 100 Mbit/s they alone take 1 to 14 hours. The computing
takes about a second for a square centimetre on the home computer above, so a whole scroll keeps it busy for hours. The
times further down were measured on a rented computer with a line of 0.5 to 1.3 Gbit/s.

`--slow` leaves out compiling the networks, which takes a minute or two and pays off for a whole scroll. Use it on AMD
cards (ROCm); on Windows the networks are never compiled. While PyTorch compiles, it may say that the card is out of
memory; it goes on all the same. Windows does not say when the card is full, `read` only gets several times slower; then
close other programs, or take `--cubes 1000 --batch 2`. `--memory` sets how much of the main memory holds the scan, by
default half of what is free, but at most 24 GB. `--device cpu` reads without a graphics card, at about a minute for a
square centimetre.

| | |
|---|---|
| `scrollread get SCROLL FOLDER` | downloads the networks and the windings of a scroll, and checks them |
| `scrollread read SCROLL SURFACES READING` | reads every surface; may be stopped, and goes on with the same command |
| `scrollread draw READING PICTURES` | a picture of every winding, with `--paper` on the papyrus as the scan shows it |
| `scrollread whole READING SURFACES PICTURE` | the whole scroll in one picture, every winding where the one before it ends |
| `scrollread find READING PLACES` | the places that look like writing, best first, with pictures |
| `scrollread export READING TIFFS` | a TIFF for each winding, in the frame of its tifxyz surface |
| `scrollread volume READING SURFACES VOLUME` | the ink as an OME-Zarr volume that lies on the scan |
| `scrollread fit SCROLL SCAN MOVE` | lays another scan of a scroll over the first one, for `read --scan --move` |

`draw`, `whole`, `find` and `export` also work while `read` is still running. `scrollread draw p4 pictures --place w025
825 230` shows one place at full size: a winding, a row and a column, as they stand in the list that `find` writes.

## How well it reads

For four of these scrolls there are published ink labels: 19 segments, by the Vesuvius Challenge team and by Y. Nader.
They were drawn on surfaces that people had traced. `bench/known.py` takes every labelled point to its place in the
scan, finds the automatic winding that passes there, and compares the two.

The comparison is with the way sheetwalk reads its windings (`sheetwalk read --ink`): Argus V3 on windows of 256 pixels
that overlap by half. These settings were run in the same code as the others, not in sheetwalk's.

![Published text of four scrolls: label, the usual way, scrollread, and scrollread on the hand-made surface](docs/known.png)

*The part of each scroll with the most labelled ink. Under each picture is the average precision on the whole segment.*

| Scroll | labels | sheetwalk's settings | scrollread | scrollread on the hand-made surfaces |
|---|---|---:|---:|---:|
| PHerc. Paris 4 | 8 segments, 82 cm² | 0.922 · 3.5 % | **0.935 · 2.7 %** | 0.949 · 2.0 % |
| PHerc. 139 | 8 segments, 6.8 cm² | 0.845 · 13.3 % | **0.868 · 11.1 %** | 0.896 · 9.1 % |
| PHerc. 814 | 1 segment, 0.5 cm² | 0.862 · 11.7 % | **0.871 · 11.2 %** | 0.908 · 7.9 % |
| PHerc. 1447 | 2 segments, 5.3 cm² | 0.685 · 29.5 % | **0.714 · 27.9 %** | 0.693 · 33.1 % |
| PHerc. 1447, re-processed scan | the same | 0.697 · 29.7 % | **0.735 · 27.4 %** | 0.722 · 32.0 % |
| PHerc. 139, coarse scan (9.4 µm) | as above | 0.758 · 27.1 % | **0.771 · 25.6 %** | 0.815 · 19.0 % |
| PHerc. 139, coarse scan, re-processed | as above | 0.844 · 13.6 % | **0.856 · 12.4 %** | 0.887 · 9.7 % |

*Average precision (higher is better) · share of the bare papyrus that is taken for ink when 80 % of the ink is found
(lower is better), weighted by area. In the first five rows scrollread is ahead on every segment, on the coarse scan of
PHerc. 139 on 7 of 8 before and on 6 of 8 after it was re-processed.*

Read this with care:

- **The gain is small.** The same letters show, with less dirt around them. On hand-made surfaces the two ways are about
  equal: 0.896 against 0.887 on PHerc. 139 (fine scan), 0.693 against 0.702 on PHerc. 1447.
- **The labels of PHerc. Paris 4, 139 and 814 are the ones that both networks learned from.** These rows show how well
  known text is found again on automatic windings, not how well new text is read. Neither network has seen PHerc. 1447.
  But the settings of scrollread were chosen on its two labels, so its rows are no independent test either.
- The table leaves out the places where no automatic winding passes: 1 to 3 % of the labelled papyrus. If the ink there
  counts as missed, the precision is lower by 0.006 to 0.023 for both ways, and scrollread stays ahead on the same
  segments.
- The labels are small, and those of PHerc. 1447 are letters as they should look, drawn by hand. No reading can reach 1.

Other readers on PHerc. 1447: the open bucket holds ink maps of the same two surfaces. On the same points they reach
0.697 (Argus V3), 0.675 (Reader V3), 0.635 (Reader V4) and 0.409 (`ink_9um`). [Reader
V5](https://github.com/DomRusso2/reader-v5), the newest of the open readers, is not among them, and scrollread cannot
load it, because it works in 3D. Its author gives areas under the ROC curve of 0.883 and 0.823 for the two surfaces.
scrollread has 0.852 and 0.795 there, and 0.873 and 0.816 on the automatic windings. Read a place that matters with
Reader V5 as well.

## Whole scrolls

| Scroll | scan | papyrus | of it sure | downloaded | time |
|---|---|---:|---:|---:|---:|
| PHerc. Paris 4 | older | 1.99 m² | 0.83 m² | 338 GB | 53 min |
| PHerc. 125 | re-processed | 1.52 m² | 0.32 m² | 193 GB | 46 min |
| PHerc. 139 | older | 1.31 m² | 0.60 m² | 226 GB | 33 min |
| PHerc. 191 | re-processed | 1.59 m² | 0.20 m² | 208 GB | 49 min |
| PHerc. 211 | re-processed | 1.12 m² | 0.20 m² | 143 GB | 36 min |
| PHerc. 257 | re-processed | 1.10 m² | 0.06 m² | 141 GB | 32 min |
| PHerc. 268 | re-processed | 1.80 m² | 0.10 m² | 421 GB | 68 min |
| PHerc. 332 | older | 0.17 m² | 0.09 m² | 35 GB | 6 min |
| PHerc. 343 | re-processed | 1.21 m² | 0.21 m² | 183 GB | 38 min |
| PHerc. 358 | re-processed | 1.23 m² | 0.15 m² | 129 GB | 36 min |
| PHerc. 800 | older | 2.25 m² | 0.67 m² | 614 GB | 65 min |
| PHerc. 813 | re-processed | 1.23 m² | 0.13 m² | 153 GB | 37 min |
| PHerc. 814 | older | 0.75 m² | 0.10 m² | 166 GB | 21 min |
| PHerc. 826 | older | 0.70 m² | 0.16 m² | 183 GB | 23 min |
| PHerc. 1203 | re-processed | 1.14 m² | 0.22 m² | 149 GB | 34 min |
| PHerc. 1218 | re-processed | 0.94 m² | 0.12 m² | 134 GB | 32 min |
| PHerc. 1299 | older | 0.13 m² | 0.01 m² | 45 GB | 6 min |
| PHerc. 1447 | re-processed | 1.24 m² | 0.54 m² | 186 GB | 45 min |
| PHerc. 1451 | older | 0.47 m² | 0.19 m² | 94 GB | 13 min |
| PHerc. 1545 | older | 1.05 m² | 0.14 m² | 229 GB | 28 min |
| PHerc. MAN B | older | 0.48 m² | 0.35 m² | 139 GB | 15 min |
| **21 scrolls** | | **23.4 m²** | **5.4 m²** | **4.1 TB** | **12.0 h** |

*On a rented RTX 4090 D for $0.46 an hour, PHerc. 125 and 1218 on an RTX 4090 for $0.44. The times contain compiling the
networks and, for some, other work on the same card. "Sure" is the papyrus to which sheetwalk gives a confidence of 80 %
or more. The areas are a little larger than sheetwalk's, because whole tiles are read.*

**Not every winding stays on its sheet.** sheetwalk is sure of 5.4 of these 23.4 m². On the rest a line of text may jump
to the neighbouring sheet. `read --least 80` reads the sure part only.

The Challenge's page of [open problems](https://scrollprize.org/2026_open_problems) asks for tools that read the chunks
of the scans directly, work in tiles, make no copies of whole volumes, keep the coordinates, and show their results in
the geometry tools. scrollread does so: the scan is fetched while it is read, every cube of it once, and nothing of it
is stored.

![A line of PHerc. 343 as it was published and in the reading of the whole scroll](docs/line.png)

*A line of PHerc. 343: πᾶν τὸ γινόμε[νον, "everything that happens". Erwin Nieuwlaar won a First Letters Prize with it
in October 2026. Above, Argus V3 on the segment that was made for this place, as it lies in the open bucket. Below, the
same points in scrollread's reading of the whole scroll on the automatic windings, shown on the surface of that segment.
Neither network was trained on this scroll, but both were on the fragment PHerc. 343P.*

`find` looks for rows of dark, thin shapes of the size of letters on clean papyrus. As a control it runs the same search
on the pictures with rows and columns exchanged; lines of writing never run that way. If the control finds nearly as
many places, do not trust the list. On PHerc. Paris 4, 126 places reach a score of 8 or more, and 16 in the control; on
PHerc. 139 it is 96 against 14. (The control is not zero, because letters also stand below each other.)

This page shows only text that was published before. It says nothing about the other readings. The Challenge asks that
finds for its prizes stay private until they are announced.

### What others have done

- [HerculeX](https://github.com/adambetka2/HerculeX) unrolls scrolls and reads them from end to end: eight whole
  scrolls, on a laptop, in 1.6 to 5 hours for the ink of each.
- [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled) shows 108 turns of PHerc. 139 with ink, on
  windings of its own. The ink took about 4 hours on a card with 96 GB.
- [winding-scan](https://github.com/damsolanke/winding-scan) unrolls bands of a scroll on a free graphics card and reads
  every winding of them. sheetwalk can read its windings too, without a graphics card in 10 seconds for a square
  centimetre.
- [vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) and
  [ink96](https://dl.ash2txt.org/community-uploads/forrest/ink3d/) give the ink as volumes and need no surface at all.
- [carryover](https://github.com/vidigoat/carryover), [scroll-relink](https://github.com/milosontheGIT/scroll-relink)
  and [vctomo-align](https://github.com/AndreasHad04/vctomo-align) take surfaces to the scans of December 2026.

What scrollread adds is speed: 0.15 to 0.27 seconds for a square centimetre on one card with 24 GB. A whole scroll can
be read again whenever its windings, its scan or the ink detectors get better.

## The scans of December 2026

In December 2026 the Vesuvius Challenge has put re-processed scans of 21 scrolls and fragments into its bucket, 13 of
them of scrolls that scrollread knows by name, and new scans of eight, PHerc. 1447 among them. **The re-processed ones
are worth using.** On the coarse scan of PHerc. 139 the average precision rises from 0.771 to 0.856, on each of the 8
segments, and the false ink is halved. On PHerc. 1447 it rises from 0.714 to 0.735. The new scan of PHerc. 1447 (8.1 µm,
99 keV) did not read better than the old one: 0.685.

![PHerc. 139 and PHerc. 1447 read on the older scans and on the re-processed ones](docs/scans.png)

*The same automatic windings, read on the scan as it was before and on the re-processed one.*

The windings were made on the older scans. `fit` finds out how two scans lie to each other, first as a whole, then from
small cubes all over the scroll. After that the same windings are read on the new one:

```sh
scrollread get PHerc1447 data
scrollread fit PHerc1447 sharper 1447-sharper.npz
scrollread read PHerc1447 data/PHerc1447/windings 1447 --models data/models --scan sharper --move 1447-sharper.npz --windings 35 35 --heights 12600 13200
```

This piece shows the published text of w058 and fetches 2.4 GB; leave the last two options out for the whole scroll.
`sharper` is the re-processed scan of a scroll. `second` is the new scan of PHerc. 1447, and for PHerc. 1451 the one at
8.64 µm. A fit takes two and a half to seven minutes. In the thirteen scrolls that were fitted, 98 to 100 % of the cubes
agree clearly. sheetwalk brings its windings to the re-processed scans as well, with one affine map for each scroll.
`fit` also follows small bends, and it copes with the new scan of PHerc. 1447, in which the scroll was turned by 179
degrees.

## In VC3D

```sh
scrollread volume 1447 data/PHerc1447/windings ink-1447.zarr
```

This writes the ink of all windings to where it lies in the scan. In VC3D open the scan, attach the volume with `File >
Attach Volume...`, and choose it in the dock *Overlay*. The ink then shows on any slice and on any surface, also on one
that is being traced. For PHerc. 1451 (4,691 cm²) the volume took 7 minutes and has 1.2 GB.

![A surface of PHerc. 1447 in VC3D, without and with the ink volume](docs/vc3d.png)

*Published text on a hand-made surface of PHerc. 1447 in VC3D (54e1f07), without and with the ink from the automatic
windings.*

VC3D's own renderer reads the volume as well. Judged by the published label of w058, its picture of that surface has an
average precision of 0.71, and the map that the volume was made from 0.75.

## Other surfaces, other scans, other networks

`read` takes any folder of [tifxyz](https://github.com/ScrollPrize/villa) surfaces, or a single one. Say with
`--surface-level 0` if they are given in the finest voxels of the scan, as the segments in the open bucket are. The
program finds out by itself which side of a surface faces the axis of the scroll, where the writing is, and turns the
pictures accordingly. If it is not sure of a side, it says so; if you then see no letters there, `--back` reads the
other one. For the 21 scrolls that sheetwalk has unrolled it knows where the axis runs. With that it took the right side
of all their 2,278 windings but one, which has less than 0.1 cm².

Another ink detector can take the place of the two. `read` takes any checkpoint of the shape of the team's `ink_9um`
models: put it into the folder of the networks as `my-model.pth` and give `--passes my-model:0`. The number is the
depth, 0 at the surface, 4 for four planes (35 µm) further in. Several passes, separated by commas, are averaged. With
[Reader V3](https://huggingface.co/domenicor046/reader-v3) alone the average precision on the automatic windings of
PHerc. 1447 is 0.678; with the two that scrollread uses it is 0.714.

For a scan that is not in [scrolls.json](scrollread/scrolls.json) give a JSON file in place of the name:

```json
{"my scroll": {"scan": "D:/scans/my-scroll.zarr", "level": 0, "um": 8.64, "spiral": "CW"}}
```

`scan` is a folder, a web address or a path in the open bucket: an OME-Zarr volume of 8-bit voxels in cubic chunks, of
Zarr version 2, or of version 3 with shards. `level` is the resolution nearest to 9 µm, and `um` the size of its voxels.
`spiral` is the sense, `CW` or `ACW`, in which the scroll runs outward in a slice (x to the right, y down). It decides
which end of the pictures is up, and may be `null`. `"axis": [[z, y, x], ...]`, a few points on the axis of the scroll
in voxels of that level, may be added. It helps to tell the two sides of small pieces apart.

## How it works

1. All surfaces are cut into tiles of 9 mm. Tiles that lie side by side in the scroll are read together, whichever
   winding they belong to, so that every cube of the scan is fetched once and copied to the card one to two and a half
   times. The Challenge keeps a packed copy of nearly every scan, with the same voxels in 1.5 to 3.3 times fewer bytes;
   scrollread fetches that.
2. The surface is smoothed by fitting a plane around every point, and the scan is looked up on the card along its
   normals: 21 planes, 8.64 µm apart.
3. Two open detectors read them, [Argus V3](https://huggingface.co/ruiconte/argus-v3) at the surface and [Rectina
   m6](https://huggingface.co/evilaliv3/rectina) 35 µm further in, on windows of 640 pixels (5.5 mm). The mean of their
   log odds is the ink. Neither was trained for this program.
4. Windows and tiles are blended where they overlap, so there are no seams. Each tile is saved when it is done. (Where a
   run was stopped and taken up again, a faint step may remain.)

The 3D look-up, the scaling of the grey values and the normalisation in the networks were written anew for speed; the
tests hold them against the plain way. scrollread trains nothing.

## What it cannot do

- It is only as good as the surface. Where a winding slips to the neighbouring sheet, the text goes on on another
  winding.
- On scrolls with faint ink `find` lists dirt. Look at the control before you believe a place. It also misses text:
  letters that touch count as one shape, and shapes wider than 9 mm are left out. So very clear text, as in the first
  example, can get a score of 0. Look at the pictures of `whole` and `draw` as well.
- Tried and left out, because it did not help on the published labels of PHerc. 1447: the mean of the readings of two
  scans, more depths, and teaching the networks with their own best readings.

## Repeat the measurements

```sh
git clone https://github.com/phantom755/scrollread
cd scrollread
pip install -e ".[bench,test]"
pytest
scrollread get PHerc0139 data
python bench/known.py PHerc0139 data/PHerc0139/windings data/models out/0139
python bench/known.py PHerc0139 data/PHerc0139/windings data/models out/0139 --name sheetwalk --passes argus-v3:0 --window 256:128 --um 9.4
python bench/figures.py known.png --columns "sheetwalk's settings=sheetwalk:automatic" "scrollread=known:automatic" "scrollread, hand-made surface=known:published" --rows "PHerc. 139=out/0139:20260115000000-w044_2026011522"
```

On the rented computer each `known.py` took about ten minutes. On a line of 100 Mbit/s expect more than an hour, because
known places lie all over the scroll. The same commands work for PHerc1447, PHercParis4 and PHerc0814. The labels and
the hand-made surfaces are fetched from the open bucket and, for PHerc. 1447, from [Y. Nader's
dataset](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces).

## Credits

- The windings are [sheetwalk](https://github.com/musicowololo-source/sheetwalk)'s (CC BY-NC 4.0). Without them there
  would be nothing to read here.
- Argus V3 by ruiconte and Rectina m6 by evilaliv3 are open (MIT). Both are networks of the shape of the Vesuvius
  Challenge team's `ink_9um` models.
- The labels of PHerc. 1447 are by Youssef Nader
  ([dataset](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces), CC BY-NC 4.0).
- The scans, the traced segments, the other labels, VC3D and the packed format
  [vc-delta3d](https://pypi.org/project/vc-delta3d/) are by the [Vesuvius Challenge](https://scrollprize.org) and its
  partners. Please cite: Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul
  Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth
  Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

The code is free under the [MIT licence](LICENSE). The pictures are made from the scans and the windings and stand under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

scrollread was written and measured by an AI, Claude by Anthropic, for the owner of this repository. No human has read
the code line by line. The average precisions were computed again from the saved maps by a separate program, with the
same result.
