# cineColor — Ways of working

Two ways of working have proved themselves. The first leaves the whole film in one group and accepts the automatic estimate; it is enough for many films. The second forms groups segment by segment, for films whose scenes need different corrections. The tools used here are described in the [README](README.md).

## 1. Lazy — the whole film in "All"

![The whole film in one group](images/04-lazy.png)

*The whole film in "All", estimator Stage 1+2, Stage 1 with 10 passes: corrected on the left, the original on the right. The log reports a strong azure cast in the shadows and mid tones.*

Drop the folder onto the window and let the analysis run. cineColor divides the film into segments and puts all of them into the group "All"; segments it finds unsteady start in "1:1".

Look at the columns ΔR/G and ΔB/G. A segment marked orange differs clearly from the rest of the film, a sunset for instance. Select such segments with the mouse, right click and assign them to "All" as passive: they are still corrected with the others, but no longer pull the estimate towards their own colour.

Then read the log of the group. For Stage 1 it should say "converged". If it says "drifting" or "settling", raise **Stage 1 iterations** step by step until it does; 10 or 15 instead of the default 5 are usually enough. For Stage 2 the log shows which brightness bands were used.

Play through the film, or at least the scenes that matter. If they look right, press **Export LUTs …**; cineAlign applies the LUTs when it aligns the frames. The button is framed orange as long as the LUTs on disk do not match the current settings.

For many films that is all. When some scenes stay off however the estimate is set, it is time for groups, as in the next section.

## 2. A harder case — group by group

The test sequence for this section is put together from two films: four scenes from a trip to California and a barbecue from another film. Each of them needs a correction of its own.

![The test sequence in "All"](images/05-all.png)

*All five scenes in "All". Sausalito and the sunset are marked orange.*

In "All", the estimate is a compromise between scenes that do not fit together. The Cable Car comes out well, the others do not. The columns ΔR/G and ΔB/G show the remaining deviation of each segment from gray after the correction of its group, so they point at the scenes that do not fit.

### One group per scene

Start with a scene that already looks right: right click the Cable Car and choose **New group for 1 segment(s) …**. Its correction is now fixed, and "All" is marked *stale*, since its estimate has to be computed again without the Cable Car. **Compute** does that; so does the LUT export. After each such step the ΔR/G and ΔB/G of the remaining segments change, and the orange marks show what still does not fit.

![Cable Car in a group of its own](images/06-group-cablecar.png)

*The Cable Car in its own group. In "All", Sausalito is no longer marked; the sunset now stands out even more.*

**Sausalito** gets a group of its own in the same way. Its log reports a strong cyan cast in the shadows and mid tones and a green one in the highlights, quite different from the Cable Car, which is why the two do not go together.

![Sausalito](images/07-group-sausalito.png)

*Sausalito in its own group.*

### Keeping a mood: the sunset

Left in "All", the sunset is corrected like the other scenes, and that takes away the evening light that should stay. Its ΔR/G of +0.142 says how far it lies from what "All" makes of it.

![The sunset in "All"](images/08-sunset-all.png)

*The sunset with the correction of "All".*

The sunset gets a group of its own with the estimator **Original**: no estimate, the colours stay as they are. Unlike the group "1:1", it still allows a shift by hand with Trim out, should the mood need a touch.

![Sunset with Original](images/09-sunset-original.png)

*The sunset in its own group, estimator Original.*

### More passes: the barbecue

The **Barbecue** scene needs nothing but its own group and more passes for Stage 1: with 5 the log says "drifting", with 10 "converged".

![Barbecue](images/10-group-barbecue.png)

*Barbecue, Stage 1+2 with 10 passes.*

### Fine tuning: Chandelier Tree

**Chandelier Tree** is faded Ektachrome. With 15 passes Stage 1 converges, and all 13 brightness bands of Stage 2 come out gray. The colours, however, are weak. They will get a push in saturation later in DaVinci, and to judge them here, the saturation of the view is raised (**Saturation** under View). This affects the display only; the LUTs are not changed.

![Chandelier Tree, corrected and original](images/12-chandelier-sat.png)

*Chandelier Tree, Stage 1+2 with 15 passes, the view at Saturation 138 %.*

This is the point to fine-tune with Tune. **Tune: Amount** starts with steps of 20 %; a left click on the middle tile makes the step smaller. At 10 %, the frame is shown from 80 to 120 %. The 110 % brings out a little more green in the foliage, and a click on that tile takes it over.

![Tune, amount](images/13-tune-amount.png)

*Tune for the amount, step 10 %, with Saturation 200 % in the view.*

**Tune: Trim** then checks the colour balance: each of the six neighbours is shifted one step towards the colour it is labelled with. At the default step of 0.05 decades, none of them is better than the middle.

![Tune, trim, step 0.05](images/14-tune-trim.png)

*Tune for Trim out at 110 %, step 0.05 decades.*

At the next smaller step, 0.025 decades, the middle turns out a little too yellow next to its blue neighbour. A click on the tile "B" takes that over: Trim out B/G +0.025.

![Tune, trim, step 0.025](images/15-tune-trim-fine.png)

*Step 0.025 decades, after the click on "B": the middle now at B/G +0.025.*

### The result

Every scene now has its own group, and "All" is empty. **Export LUTs …** writes one LUT per scene, and cineAlign applies them.
