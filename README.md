# Face Builder

Turns a photo into a face for your Road to the Show player in MLB The Show 26 on PC.

Drop in a photo. The tool sets the game's own face sliders, hair, beard, skin and eyes to match it, and can write the face into your career for you. It uses the same options as the in-game editor, so you can keep changing the face there afterwards.

**[Download the latest version](../../releases/latest)** (Windows, about 250 MB, nothing to install)

> This is a first beta. Faces come out recognizable for some people and only similar for others.

## How to use it

1. Unzip the whole folder and double-click **Face Builder.cmd**. It opens a page in your browser. Windows may warn you because the tool isn't signed: choose *More info*, then *Run anyway*.
2. The first time, pick the folder your game is installed in (for example the Fastball folder) and press **Start**. This takes less than a minute.
3. Drop in a photo: one man, looking straight at the camera, in even light. A face takes about 20 seconds.
4. Not quite right? Under **Change the look** you can pick another hairstyle, beard, eyebrows or colors and see them on the head.
5. Close the game, pick your career and press **Write to this career**. The face is there the next time you load it.

Changed your mind? **Put the old face back** returns the face you had before and keeps every game you played since. Every change also leaves a full copy of the save in `my-faces\backups`.

You can also type the settings in by hand from the list. That comes close but not all the way: the editor has no row for a few sliders and no numbers for colors.

## Good to know

- **Your photos stay on your PC.** The tool never goes online.
- **No game files are included.** It reads what it needs from your own copy of the game (version 1.0.20) and changes nothing there except the career you pick.
- The heads in the tool show shape, skin tone, eyes, brows, beard and hair, drawn from your game's own files. The lighting in the game is different.
- It has only learned men's faces.
- A cap hides the hair, so then the hairstyle is a guess. Check it and pick another one if it's wrong. It recognizes locs and braids beside the face for some people and misses others.
- Pale brows, long fringes and eyelid shapes are the weak spots.
- Use your own photo, or one of an adult who is fine with it.

## Something wrong?

[Open an issue](../../issues) and say what you did and what you saw. Please don't post photos of other people.

## The code

`app/facetool` is the window, `app/facescan` turns the photo into settings. The trained files are only in the download.

The code is under the [MIT License](LICENSE). The trained files learned partly from the CelebA and CelebAMask-HQ research data sets, so please don't use those files for anything commercial. Face points come from Google's MediaPipe and face features from SFace in the OpenCV model zoo, both Apache 2.0.

This is a free fan project. It is not made or approved by MLB, San Diego Studio or Sony.
