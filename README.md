# cineColor — Primary Colour Correction of Film Scans

![cineColorQt with real data](images/01-cineColorQt.png)

*cineColorQt — segments of the film on the left, the corrected frame in the middle, groups and their settings on the right.*

Super 8 material shows all kinds of colour casts. They can come from the scene, from the film stock and its ageing, or from the scanner. Correcting them with the primary colour wheels of DaVinci Resolve was too laborious for me: too many controls, each affecting the others.

So the idea was to automate it. The result is a program that first analyses a film and then estimates values for lift, gamma and gain, similar to DaVinci, and goes a bit beyond that. In some cases the transfer curves that lift, gamma and gain can produce are not enough. cineColor therefore works in two stages: Stage 1 searches for the best lift, gamma and gain, and Stage 2 then adjusts each of 13 brightness bands individually to smooth out the remaining deviations.

The core idea of the automatic estimate is to find gray areas in the frames and to correct the colours so that these areas come out gray. This does not always work, and for those cases there are manual controls at several points of the pipeline. In the extreme case the user marks the areas that should be gray, as "gray picks".

The colours can also be shifted by hand, both at the input and at the output of the estimator. Shifting the output allows, for example, to make a scene a bit sunnier again than it came out of the correction.

cineColor is one of the cineTools, next to [cineFlow](https://github.com/cpixip/cineFlow) and [cineAlign](https://github.com/cpixip/cineAlign).

## How it works

Work starts by dropping a folder onto the window. It is either a folder with the frames of a film, or a project folder whose scenes are the folders one level below it. Folders the cineTools create themselves, such as `_LUT` and `_cineColor`, are never taken as scenes. If a folder holds frames and scene folders at the same time, cineColor asks whether to use only the frames in the folder itself. Video files are not read.

The frame number is read from the digits at the end of the file name, as DaVinci writes it (`Frame_00012345.tif`). The LUTs are later assigned to the frames by these numbers, so cineColor checks that the assignment is unique: every frame needs a number, and no number may occur twice. Gaps in the numbering are accepted.

The program then analyses the frames and divides the film into segments of coherent colour. A gap in the frame numbers and the boundary between two scene folders always start a new segment.

All segments are first put into one large group, "All".[^1] In a first check, take segments whose ΔR/G or ΔB/G is marked orange out of the estimate by removing their checkmark, or select several of them and assign them to "All" as passive with a right click; such a segment is then *passive*. Typically these are scenes of a sunset, for example. Taking these outliers out usually stabilises the estimate.

This is the moment to look at the whole film, or at least at the important scenes. The computed correction may well be usable already. cineColor then offers two ways to get the corrected material.

**Export LUTs …** writes the LUTs into the sub-folder `_LUT` of the material: `csample.cube` for the group "All", and one `csample_<first>-<last>_<group>.cube` for each range of frames in another group. The sister program [cineAlign](https://github.com/cpixip/cineAlign) finds them there and applies them while it aligns the frames to the sprocket hole, so colour correction and alignment come out of one run.

Alternatively, **Export Material …** renders the corrected film directly from cineColor, as TIFF, PNG or JPG. The files are named by their frame number (`frame_00012345.tif`) and go either into one folder or into one folder per segment, as scenes for [cineFlow](https://github.com/cpixip/cineFlow).

cineColor uses a number of keyboard shortcuts; the key `h` shows an overview.

If the simple approach with the group "All" does not lead to success, there are several other options. Sometimes it helps to put a scene or a sequence whose colours are off into a group of its own: right click in the segment list and choose **New group for n segment(s) …**, or use the button **New group …** above the list. A typical case that calls for this is a part of the film with both night and daylight shots. Here it can make sense to introduce a group "daylight" and a group "night time" and to have them estimated separately.

The same context menu assigns segments to a group as active or passive. The transformation is estimated only from the segments of a group that are active; the passive ones are corrected with it, but do not contribute to it. This way a single scene with many gray tones can be used for the estimate (set to active), and the resulting transformation applied to 20 or 30 other scenes that ended up on the same reel at the same time (same group, but passive).

For extreme cases in which the automatic estimate fails, cineColor offers the "Picks" mode. Here the user sets test points by hand on parts of the image that are known to be gray. If even this does not help, there is a completely manual mode, in which the colours are shifted with the mouse in the vectorscope (see below).

Two ways of working have proved themselves: leaving the whole film in "All", and forming one group per scene. [WORKFLOWS.md](WORKFLOWS.md) goes through both, step by step, with examples.

[^1]: Segments that the analysis finds unsteady (roll ends, splices, flashes; marked `~` after their number) start in "1:1" instead, without correction.

## The estimators

Each group has its own estimator, chosen with the buttons in section 1 of the group panel:

| | |
|---|---|
| **Original** | no estimate; only the manual shift with Trim out applies |
| **Stage 1** | lift, gamma and gain per channel, through three gray anchors in the shadows, mid tones and highlights |
| **Stage 2** | Stage 2 alone, without Stage 1 |
| **Stage 1+2** | Stage 1, then Stage 2 on its result — the default |
| **Picks** | from the gray picks of the group |
| **LUT** | an imported LUT, as it is |

Stage 1 is iterated: each pass picks the least saturated pixels anew under the correction found so far (default 5 passes). With a strong cast this helps; with a dominant scene colour such as sand or grass, the picks drift towards that colour.

Stage 2 looks for the gray cluster in each of the 13 brightness bands. A cluster that lies farther from neutral than the tolerance (default 0.06 decades) counts as coloured, and its band is not used. With too few usable bands, Stage 2 is dropped.

The log below the group panel sums up the estimate. For Stage 1 it names the cast found in the input at the three anchors, in words, and how the passes ended: "converged" means the last pass moved the anchors by less than 0.003 decades, "settling" by less than 0.01 and still decreasing, "drifting" in orange means they were still moving. More passes help in the last two cases. For Stage 2 it shows which bands were used, from dark to bright: ✓ gray, ✗ coloured, · empty. Warnings are orange. The checkbox **details** adds the full protocol of the fit.

## Amount and trims

**Amount** scales the estimate, from 0 to 150 %. At 0 % only Trim out remains. This is probably the easiest option for fine tuning an automatic estimate - setting this value to 60% or so will reduce for example overcompensation which might occur for very sunny scenes.

The two **trims** shift red and blue against green, in decades, by up to ±0.15. The shift is constant up to the highlights and fades out towards white.

- **Trim in** acts before the estimator: the estimator works on the shifted material. It helps where a strong cast leaves Stage 2 too few gray bands. Often the estimate absorbs it; sometimes it stays in the result. The amount scales it together with the estimate. With the estimator Original, which has no estimate, Trim in would do the same as Trim out and is not available.
- **Trim out** acts after estimate and amount. It is the last touch by hand and is not scaled by the amount.

Values other than zero are shown in orange. The checkbox **active** next to Trim out switches it off in the display only, to compare; the LUTs and the exported material keep it. Switching off Trim in removes it from the computation altogether. **Reset** sets a trim back to zero; a double click on the amount slider or its label resets the amount.

Try **Trims** if the **Amount** slider does not improve the result. 

## Tune

Small corrections are easier to judge side by side than one after the other. **Tune** (`T`, backwards with `Shift`+`T`) shows the frame several times next to each other: the current setting in the middle, around it variants one step away. It works like a ring-around in the darkroom.

![Tune, amount](images/02-tune-amount.png)

*Tune for the amount: the current 65 % in the middle, steps of 20 % on either side. Shown with Sat 200 %, so that the differences are easier to see.*

![Tune, trim](images/03-tune-trim.png)

*Tune for Trim out, step 0.05 decades: each neighbour shifted towards the colour named on it. Also with Sat 200 %.*

- **Amount** shows a row: the current amount in the middle, one and two steps less on the left, more on the right.
- **Trim** shows seven tiles: the current Trim out in the middle, and around it six neighbours, each one step towards the colour it sits at in the vectorscope. Blue is on the right, then counter-clockwise magenta, red, yellow, green and cyan.

A click on a neighbour takes over its value, and that tile moves to the middle. `Shift`+click also takes the next smaller step, `Ctrl`+click the next larger one. On the middle tile, a left click makes the step smaller and a right click makes it larger. Values beyond the limits of a control are not shown.

All tiles show the same part of the frame. Drag in the middle tile to move it, use the wheel to zoom. A double click shows the whole frame again. Holding `O` shows the original in the middle tile. `Esc` switches Tune off.

The steps start at 20 % for the amount and at 0.05 decades for the trim, about CC05. Both can be set in `cineColorQt_settings.json` (`tune_amount_step`, `tune_trim_step`).

## Working with the vectorscope

The vectorscope at the bottom right shows the colours of the visible part of the frame: **In**, the material after Trim in, and **Out**, the result. A click on "In" or "Out" shows or hides that cloud. The mouse wheel changes the gain, and the circles mark the colour under the mouse pointer in the image.

With only one of the two clouds shown, dragging inside the circle shifts it:

- dragging **Out** sets Trim out, and the image follows at once;
- dragging **In** sets Trim in; the estimate is recomputed when the mouse is released. With the estimator Original, dragging always sets Trim out.

`Esc` while dragging cancels the drag. The distance moved does not depend on the gain of the display; one pixel is about 0.0025 decades. With both clouds shown, nothing is dragged.

The estimator **Original** together with dragging is the completely manual mode: no estimate, only the shift by hand. With any other estimator, dragging Out shifts the result of the estimate.

## Working with gray picks

They are the last semi-automatic colour correction option if the other algorithms fail. In this mode, you choose image areas which you know to be "gray", that is, without colour.

A `Shift`+click on a gray area of the frame sets a gray pick; the square shows the area that is sampled. A new pick selects the estimator "Picks" for its group. With one pick the correction is a gain, with two lift and gain, from three on gamma as well; Stage 2 is not used. Best are three picks, one each in the shadows, the mid tones and the highlights.

Only picks on active segments count. Picks on passive segments are drawn pale and have no effect.

A right click on a pick deletes it from the current version. `P` and `Shift`+`P` jump to the next and previous frame with picks; with the estimator "Picks", the group panel lists these frames as well. Choosing another estimator keeps the picks, so the result with and without them can be compared.

Picks belong to a version of the group (next section). If a segment moves to another group, its picks stay with the version they were set in, and count again when the segment comes back.

## Comparing with versions

A group can hold several versions of its settings. `Ctrl`+`Y` creates a new version as a copy of the current one, `Ctrl`+`B` and `Ctrl`+`N` step to the previous and next version, `Ctrl`+`X` deletes the current one. The version shown is the one that counts, also for the LUTs and the exported material.

A version holds the estimator, the amount, both trims, the Stage 1 passes, the Stage 2 tolerance and the gray picks. Segments, checkmarks and an imported LUT are the same for all versions of a group.

Different sets of gray picks are compared this way: `Ctrl`+`Y`, delete or add picks in the new version, then step back and forth.

Versions can also be compared side by side. `Ctrl`+`W` holds the correction shown on the left half of the split line (split mode **Held | Corr**); the right half follows the current settings. Step to another version, or change amount and trims, and compare. `Ctrl`+`W` again holds what is shown then, so any version can serve as the reference. The left banner names the version the held state belongs to, or "earlier state" if that version has since been changed or deleted. Choosing another split mode releases the hold.

Another option available with versions: you can have one version using Stage 1+2, and another using a LUT imported from somewhere else. 

## Importing existing LUTs

A `.cube` written by cineColor, from this film or another one, can be dropped onto the window:

- dropped on the image, it becomes a new, empty group with the LUT as its correction; segments are assigned to it afterwards;
- dropped on a row of the group list, it goes into that group and becomes its estimator "LUT". Segments, versions and picks stay.

When cineColor writes new LUTs, it renames the existing ones to `.cube.alt`. These can be dropped as well.

Right click a group and choose **Copy to new group (frozen) …** to keep the current state of a group as a fixed LUT before working on: an empty group with that LUT. If the earlier state turns out better, move the segments into the copy.

## The analysis area

The analysis looks at a fixed part of each frame, so that sprocket holes, frame lines and the borders of an overscan stay out of it. Key `5` shows this area as a yellow frame on top of the current view: drag its edges to resize it, or drag inside it to move it. Pressing `5` again hides it; if the area was changed, cineColor asks whether to analyse the film again. Segments, groups and picks are kept, only the estimates are computed anew.

The area is stored with the material. New material starts with the area used last.

## Installation

cineColor is a set of Python scripts; put all of them in one folder. One of them, `cinemedia.py`, is shared with the other cineTools, and each tool comes with its own copy. If Python loads an older copy of a file — from another folder earlier in its search path, for instance — cineColor says so at start and names the file.

It needs Python 3.11 or newer and these packages; `tifffile` is optional and reads TIFF faster:

```
pip install numpy scipy opencv-python PyQt5 matplotlib
```

Then start it:

```
python cineColorQt.py
```

## Finally

The key `h` lists keys and mouse actions. Most controls explain themselves in their tooltips. Beyond that, you are on your own.

## Status

This is version 4.5: working software that one person uses on his own films, published in the hope that it is useful to others.

**No support is promised.** Bug reports are welcome and will be read.

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).

Commercial licences are available for use cases the GPL does not cover.
Enquiries: license@pixelcircus.com

Copyright (C) 2026 Dr. R. Henkel
