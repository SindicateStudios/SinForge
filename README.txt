SINFORGE
========

NEEDS
  Windows 10 or 11, an NVIDIA card with 8 GB, 16 GB of RAM (32 GB is better),
  and about 50 GB of free disk space. An SSD helps a lot.

INSTALL
  1. Unzip the folder somewhere simple, such as C:\ImageStudio. Don't use the Desktop
     if OneDrive backs it up, or your images could be uploaded.
  2. Double-click setup.bat and leave it running. It downloads about 45 GB.
  3. Double-click start.bat. SinForge opens in your browser.
  After setup it works offline. Nothing is uploaded.

GETTING ACCURATE IMAGES
  - Use Accurate mode. Use Fast mode to try ideas.
  - Write full sentences: who or what, what they are doing, where, the light, the camera angle.
  - Say where things go: "on the left", "behind him", "in the foreground".
  - Give numbers and colours: "three red lanterns", not "some lanterns".
  - For text in the image, put the exact words in quotes.
  - Make 4 images at once, keep the best, click the best one, then press "Refine selected" under "Make it bigger".
  - To change one thing, tick "Keep this seed" under Advanced and edit the description.

MORE MODELS
  - Open Get more models to download CyberRealistic v10 DMD2 (realistic), Illustrious v16 DMD2
    (anime) or CuteYukiMix (cute anime), or paste a CivitAI link to an SDXL, Illustrious, Pony,
    NoobAI or SD 1.5 checkpoint. Then pick it under Model.
  - Or put any .safetensors checkpoint in models\sdxl and click the arrow next to Model.
  - DMD2 models: 8 steps, prompt strength 1, LCM sampler. At strength 1 the Keep out list is
    not used; at 1.5 it is, but images can look burnt.
  - These models read about 75 words at a time; longer descriptions are read in parts.
  - SD 1.5 models draw smaller images (about 512 x 768). Use Make it bigger afterwards.
  - CuteYukiMix is for images with 18+ mode off only.
  - A model from CivitAI comes with its own licence; check it on its page before selling images.

GRAPHICS CARDS
  - SinForge checks the card each time it starts and uses the best models that fit.
      under 11 GB     compressed models (Q5), made for 8 GB cards
      11 to 19 GB     near full quality (Q8), and full HD images from 16 GB
      20 GB and up    full-size models (BF16) with FP32 decoding, images up to 2048 x 2048. Needs
                      24 GB of RAM or more.
  - Settings shows what it chose. After moving to a bigger card, press the button there to get
    the better models. If the card fills up, SinForge switches to its memory-saving way by itself.

UPDATES
  - Settings > Check for updates, then Install. Or Update from a file, if you were sent one.
  - Only the program changes. Models, images, characters and settings stay as they are. The old
    program files are kept in the "previous version" folder.

PROMPT MAKER
  - Open Prompt maker under Generate, type a rough idea ("bunny girl in an onsen at night") and
    press Write it. It writes the description and Keep out list for the Model you picked,
    following 18+ mode and the Character. Length can be full, 150 or 77 characters.
  - Or upload a picture or video: it describes it and writes a prompt for an ORIGINAL image like
    it. In 18+ mode only the scene, style, light and camera carry over; the person is always a
    new fictional adult. Uploads that look like they show anyone under 18 are refused.
  - A video also gives the movement for Make a video (with 18+ mode off).
  - It uses the language model already in SinForge. Reading pictures downloads a 4 GB model
    the first time.

VOICE
  - The Voice tab turns scripts into speech: ready-made voices, a voice you describe, or a copy
    of a voice from a 5 to 20 second clip (yours, or someone who agreed). Save voices to reuse.
  - Press Set up voice once (about 3 GB). Each kind of voice downloads about 4.5 GB the first
    time it is used. Results go in the Voice folder next to General, as MP3 and WAV.
  - Long scripts are read in parts and joined. Scripts mentioning anyone under 18 are refused.

MAKING LOTS OF IMAGES
  - Write choices in brackets: a {red|black|white} jacket. You get one image of each, with
    the same seed, so only those words change.
  - A rough preview shows while an image is made. Press Stop if it is going wrong. Click the
    preview to make it bigger or smaller.
  - Find images searches your old descriptions by word, character, date or star.
  - Set How many to 8, star the good ones, then press Bin the rest. Only images made
    together with a starred one go, and they go to the Recycle Bin.
  - Queue it adds the current form to a list. Open Queue and press Run to make them all.
  - Click an old image and press Use its settings to get its prompt, seed and size back.

POSES
  - Open Pose, pick one and describe the same pose in words too. It always uses Fast mode.

VIDEO
  - Click an image, open Make a video, and say what should move. Keep it to one or two
    movements. There is no sound. 18+ images can't be used.
  - Longer videos: pick 30 seconds or 1 minute and write one move per line. Each 5-second
    part carries on from the last frame of the one before. Or press "Add 5 seconds to this
    video" to keep going one part at a time. The person slowly drifts over a long video.

FINISHING
  - Cut out or extend: a transparent PNG of the person, or a wider or taller picture.
  - Make it bigger: 2x or 4x for banners, print and merch.
  - Add text: titles with outline, glow and your own fonts.

BEFORE YOU STREAM
  - Press Hide 18+ (top right) or the F9 key while this page is in front. It stops any running image, clears the screen, the
    queue and Undo, and switches 18+ mode off. Your saved images stay in their folder.

KEEPING THE SAME CHARACTER
  - Open "Create or edit a character", choose gender, body type, bust size, hair and so on,
    press Write the description, edit it if you like, then give it a name and save.
  - Pick the character, then describe only the scene: "She is reading in a cafe".
  - Use Fast mode. Make several and keep the closest matches.
  - To change one image (clothes, light, expression), click it and tick
    "Start from the selected image".
  - "Upload a photo" lets you start from your own picture. Uploads, and anything made
    from them, can't be used in 18+ mode, because they may show a real person.

PORTRAITS AND STYLES
  - Turn on 18+ mode and pick one of the (18+) styles.
  - Open View to set the camera angle, which way they face, body position, framing and lens.
    Pick several to get one image of each.
  - Press Random for a new prompt. Edit it or press again. Open Randomizer to choose what
    gets shuffled, add your own words, or make a set where every image is different.
  - Write [place], [outfit] or [light] in any prompt for a random pick in each image.
  - Bad hand or soft face? "Change part of it", paint it, choose "Sharpen its detail",
    and describe only that part.

CHANGING ONE THING AND UNDO
  - To keep the exact same person and change only a jacket: click the image, press
    "Change part of it", paint over the jacket, edit the words, press Apply change.
    Everything you don't paint stays identical.
  - Undo and Redo step through your results. Undo never deletes image files.

18+ MODE
  Off by default, and off again each time you start the app.
  Images are saved by themselves in Pictures\SinForge: 18+ ones in the "18+" folder,
  the rest in "General". Pick another place under Settings, Choose folder.
  Adults only: descriptions that mention anyone under 18 are refused.
  Don't make sexual images of real people. In many places that is a crime.

IF SOMETHING GOES WRONG
  Out of memory  Close Unreal, games and other heavy apps, or pick a smaller size.
                 Still failing: open download_models.py, change Q5_K_M to Q4_K_M,
                 and run setup.bat again.
  Very slow      Usually the same cause: the card is full. Close other apps.
  No card found  Update the NVIDIA driver, restart, run setup.bat again.

MODELS
  Z-Image and Z-Image-Turbo by Tongyi-MAI (Apache 2.0), compressed versions by jayn7.
  Real-ESRGAN x4plus for enlarging (BSD 3-Clause).
  NudeNet 320n for checking images while 18+ mode is off (AGPL-3.0, see NudeNet-LICENSE.txt).
  Qwen3-TTS voices and Qwen3-VL-2B picture reading by Qwen (Apache 2.0).
