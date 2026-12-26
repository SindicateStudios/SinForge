"""SinForge: the window. Runs only on this computer."""
import os
import sys
import urllib.request

# Everything is already on disk after setup, so never contact the internet from here.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import store
import updater

PORTS = range(7860, 7865)
SIGNATURE = "Everything runs and stays on this computer."

CSS = """
.gradio-container { max-width: 1400px !important; margin: 0 auto; }
#title h1 { font-size: 1.6rem; font-weight: 650; letter-spacing: -0.02em; margin: 0; }
#title p { margin: 2px 0 0; color: var(--body-text-color-subdued); }
#prompt textarea { font-size: 1.05rem; line-height: 1.5; }
.gradio-container { overflow: clip !important; }
/* Messages and the progress bar share one strip, which stays in view while you use the tools further down. */
#strip { position: sticky; top: 0; z-index: 50; gap: 8px; padding: 10px 0 12px; background: var(--body-background-fill); }
#strip .block, #strip .html-container { position: static !important; overflow: visible !important; padding: 0 !important; border: 0; }
#strip .wrap { display: none !important; }  /* Gradio's own loading overlay */
#status { min-height: 24px; line-height: 24px; }
#meter-text { position: absolute; top: 10px; left: 0; right: 0; height: 24px; line-height: 24px; display: flex;
  justify-content: space-between; gap: 16px; white-space: nowrap; opacity: 0; transition: opacity .2s; }
#meter-name { overflow: hidden; text-overflow: ellipsis; }
#meter-left { color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
#meter-track { height: 10px; border-radius: 5px; overflow: hidden; background: var(--neutral-800); }
#meter-fill { height: 100%; width: 0; border-radius: 5px; background: var(--primary-500); transition: width .6s linear; }
.busy:not(.note) #meter-text { opacity: 1; }
.busy:not(.note) #status { visibility: hidden; }
.waiting #meter-fill { width: 30% !important; transition: none; animation: meter-slide 1.6s ease-in-out infinite; }
@keyframes meter-slide { from { transform: translateX(-100%); } to { transform: translateX(334%); } }
@media (max-width: 1500px) { #meter-text { right: 116px; } }  /* room for the Hide button */
@media (prefers-reduced-motion: reduce) { .waiting #meter-fill { width: 100% !important; opacity: .35; animation: none; } }
#stage { position: relative; }
#stage .block:has(#sketch), #stage .html-container { position: static !important; overflow: visible !important; }
#sketch { display: none; position: absolute; right: 16px; bottom: 16px; width: 230px; z-index: 20; padding: 0; cursor: pointer;
  border: 1px solid var(--border-color-primary); border-radius: var(--radius-md); overflow: hidden; background: var(--neutral-900); }
#sketch.on { display: block; }
#sketch.big { inset: 40px 12px 12px 12px; width: auto; border: 0; background: var(--block-background-fill); }
#sketch img { display: block; width: 100%; height: auto; margin: 0; }
#sketch.big img { height: 100%; object-fit: contain; }
#sketch span { position: absolute; left: 8px; bottom: 8px; padding: 2px 8px; border-radius: 4px; background: #000a; color: #fff; font-size: 12px; }
#actions button { white-space: nowrap; padding-left: 8px; padding-right: 8px; }
#hide { position: fixed; top: 10px; right: 8px; padding: 4px 8px; z-index: 60; width: auto; min-width: 0; }
#sweep { border: 1px solid var(--color-accent); border-radius: var(--radius-md); padding: 12px; }
footer { display: none !important; }
"""

METER = """
<div id="meter" role="progressbar" aria-label="Progress" aria-valuemin="0" aria-valuemax="100">
  <div id="meter-text"><span id="meter-name"></span><span id="meter-left"></span></div>
  <div id="meter-track"><div id="meter-fill"></div></div>
</div>
"""

# The image shown large must always be the one the buttons work on.
MATCH_SELECTION = """number => setTimeout(() => {
  const stage = document.getElementById('stage'), large = stage.querySelector('.preview');
  if (number < 0) { if (large) stage.querySelector('button[aria-label="Close"]')?.click(); return; }
  if (!large) { stage.querySelectorAll('.grid-container button')[number]?.click(); return; }
  const small = large.querySelectorAll('.thumbnail-item')[number];
  if (small && !small.classList.contains('selected')) small.click();
}, 120)"""

SKETCH = """<div id="sketch" title="Click to make this bigger or smaller"><img alt="Rough preview"><span>Rough preview</span></div>"""

# Keeps the bar up to date. Messages that arrive during a run, such as "Added to the queue", get a few seconds.
PAGE_SCRIPT = """() => {
  if (window.imageStudioReady) return;  // Gradio can run this more than once
  window.imageStudioReady = true;
  const get = id => document.getElementById(id), strip = () => get('strip');
  document.body.classList.add('dark');
  document.documentElement.style.colorScheme = 'dark';  // dark scrollbars
  let running = false, last = 0, misses = 0, note, watched, said;
  const message = () => (watched?.querySelector('.md, .prose')?.textContent || '').trim();
  let size = null;  // until you click it, the rough preview is big when there is nothing else to look at
  const sketch = picture => {
    const box = get('sketch');
    if (!box) return;
    box.classList.toggle('on', !!picture);
    if (!picture) { box.querySelector('img').removeAttribute('src'); size = null; return; }
    box.querySelector('img').src = picture;
    box.classList.toggle('big', size ?? !get('stage').querySelector('.grid-container, .preview'));
  };
  document.addEventListener('click', event => {
    const box = event.target.closest?.('#sketch');
    if (box) { size = !box.classList.contains('big'); box.classList.toggle('big', size); }
    if (event.target.closest?.('#hide')) cover();
    if (event.target.closest?.('#restart')) comeBack();
  }, true);
  const comeBack = async () => {
    const up = async () => { try { return (await fetch('/image-studio/progress', {cache: 'no-store'})).ok; } catch { return false; } };
    const pause = () => new Promise(done => setTimeout(done, 1000));
    for (let i = 0; i < 20 && await up(); i++) await pause();
    for (let i = 0; i < 120 && !await up(); i++) await pause();
    location.reload();
  };
  // Covers the whole page at once, and uncovers it when everything 18+ is gone.
  const cover = () => {
    document.exitFullscreen?.().catch(() => {});
    sketch(null);
    if (get('cover')) return;
    const sheet = document.createElement('div');
    sheet.id = 'cover';
    sheet.style.cssText = 'position:fixed;inset:0;background:#09090b;z-index:99999';
    document.body.append(sheet);
    let presses = 1;
    const since = Date.now(), wait = setInterval(() => {
      const gone = message().startsWith('Hidden.') && !get('stage').querySelector('.grid-container img, .preview img');
      const waited = Date.now() - since;
      if (gone && waited > 400) { clearInterval(wait); sheet.remove(); return; }
      if (waited > 1500 * presses && presses < 4) { presses++; get('hide').click(); }  // it can get lost while busy
      if (waited > 8000) { clearInterval(wait); location.reload(); }  // a fresh page has nothing on it; never uncover this one
    }, 100);
  };
  document.addEventListener('keydown', event => {
    if (event.key === 'F9') { event.preventDefault(); get('hide').click(); }
  }, true);
  const draw = now => {
    const fill = get('meter-fill');
    if (!fill) return;
    if (get('status') !== watched) {
      watched = get('status');
      said = message();
      new MutationObserver(() => {
        const text = message(), same = text === said;
        said = text;
        if (!running || !text || same) return;
        strip().classList.add('note'); clearTimeout(note);
        note = setTimeout(() => strip().classList.remove('note'), 4000);
      }).observe(watched, {childList: true, subtree: true, characterData: true});
    }
    if (now.running) {
      if (!running) { strip().classList.remove('note'); fill.style.transition = 'none'; fill.style.width = '0%';
        fill.offsetWidth; fill.style.transition = ''; }
      get('meter-name').textContent = now.name;
      get('meter-left').textContent = now.waiting ? '' : Math.round(now.percent) + '%' + (now.left ? ' · ' + now.left : '');
      fill.style.width = now.percent + '%';
      get('meter').setAttribute('aria-valuenow', Math.round(now.percent));
      sketch(now.preview);
      document.title = now.waiting ? 'SinForge' : Math.round(now.percent) + '% · SinForge';
      last = now.percent;
    } else if (running) {
      fill.style.width = last > 85 ? '100%' : '0%';
      if (last > 85) setTimeout(() => { if (!running) { fill.style.transition = 'none'; fill.style.width = '0%';
        fill.offsetWidth; fill.style.transition = ''; } }, 1200);
      sketch(null);
      document.title = 'SinForge';
    }
    running = now.running;
    strip().classList.toggle('busy', running);
    strip().classList.toggle('waiting', running && now.waiting);
  };
  const ask = async () => {
    try { draw(await (await fetch('/image-studio/progress', {cache: 'no-store'})).json()); misses = 0; }
    catch { if (++misses === 6) draw({running: false}); }
    setTimeout(ask, running ? 400 : 700);
  };
  ask();
}"""


def already_open() -> str | None:
    """The address of an SinForge that is already running, so a second click doesn't start another."""
    for port in PORTS:
        url = f"http://127.0.0.1:{port}/"
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=2) as page:
                if SIGNATURE.encode() in page.read(50_000):
                    return url
        except OSError:
            continue
    return None


def build(gr, act):
    import lettering
    import poses
    import video
    import checkpoints
    import voice
    import card
    from engine import DEFAULT_NEGATIVE, LEVEL, MODELS, MODES, SIZES, STYLES
    from writer import LENGTHS
    import dice
    import people
    import views

    def allow(folder):
        if str(folder) not in app.allowed_paths:
            app.allowed_paths.append(str(folder))

    browsers = [store.DEFAULT_BROWSER, *store.installed_browsers()]
    browser_now = store.chosen_browser()
    fonts = lettering.fonts()
    with gr.Blocks(title="SinForge", delete_cache=(3600, 86400)) as app:
        history, chosen = gr.State([]), gr.State(None)
        past, future = gr.State([]), gr.State([])
        edit_source, sweep_list = gr.State(None), gr.State([])
        gr.Markdown(f"# SinForge\n{SIGNATURE}", elem_id="title")
        hide = gr.Button("Hide 18+ (F9)", elem_id="hide", size="sm")
        with gr.Tabs():
            with gr.Tab("Images", id="images"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=360):
                        prompt = gr.Textbox(
                            label="Describe the image", lines=6, max_lines=10, elem_id="prompt",
                            placeholder="A rain-soaked neon street at night, a man in a red jacket filming with a "
                                        "phone on a gimbal, ramen stall on the left, reflections on the road",
                            info="Write choices in brackets to get one image of each: a {red|black|white} jacket.",
                        )
                        with gr.Row(elem_id="actions"):
                            go = gr.Button("Generate", variant="primary", scale=3)
                            halt = gr.Button("Stop", scale=1, min_width=80)
                            spark = gr.Button("Random", scale=1, min_width=80)
                            later = gr.Button("Queue it", scale=1, min_width=80)
                        with gr.Accordion("Prompt maker", open=False, elem_id="prompt-maker"):
                            idea = gr.Textbox(label="Your rough idea", lines=2,
                                              placeholder="bunny girl relaxing in an onsen at night",
                                              info="Or upload a picture or video to get a prompt for an original "
                                                   "image like it. Uses the Model, 18+ mode and Character below.")
                            idea_file = gr.File(label="Picture or video (optional)", type="filepath", height=110,
                                                file_types=[".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov",
                                                            ".webm", ".mkv", ".gif"])
                            with gr.Row():
                                idea_length = gr.Dropdown(LENGTHS, value=LENGTHS[0], label="Length", scale=2)
                                idea_go = gr.Button("Write it", variant="primary", scale=2)
                            idea_note = gr.Markdown("")
                        with gr.Accordion("Queue", open=False) as queue_panel:
                            queue_list = gr.Markdown("Nothing waiting.")
                            with gr.Row():
                                queue_go = gr.Button("Run", variant="primary", min_width=80)
                                queue_back = gr.Button("Remove last", min_width=80)
                                queue_empty = gr.Button("Clear", min_width=80)
                        with gr.Row(equal_height=True):
                            mode = gr.Dropdown(
                                list(MODES), value="Accurate", label="Model", scale=5, elem_id="model",
                                info="Accurate follows the description most closely. Fast is for trying ideas. "
                                     "Add more under Get more models.",
                            )
                            look_again = gr.Button("↻", scale=0, min_width=44, size="sm", elem_id="look-again")
                        with gr.Row():
                            size = gr.Dropdown(list(SIZES), value=next(iter(SIZES)), label="Size")
                            style = gr.Dropdown(list(STYLES), value="None", label="Style")
                        count = gr.Slider(1, 8, value=1, step=1, label="How many")
                        adult = gr.Checkbox(
                            label="18+ mode",
                            info="Allows nudity and sexual content. Fictional adults only: don't make sexual "
                                 "images of real people. Saved in a separate folder.",
                        )
                        with gr.Accordion("View", open=False):
                            many = dict(multiselect=True, value=[], min_width=160)
                            with gr.Row():
                                angle = gr.Dropdown(list(views.ANGLES), label="Camera angle", **many)
                                facing = gr.Dropdown(list(views.FACING), label="Which way they face", **many)
                            with gr.Row():
                                stance = gr.Dropdown(list(views.BODY), label="Body position", **many)
                                framing = gr.Dropdown(list(views.FRAMING), label="Framing", **many)
                            with gr.Row():
                                lens = gr.Dropdown(list(views.LENS), label="Lens", **many)
                                with gr.Column(min_width=160):
                                    own_eyes = gr.Button("Looking down (own eyes)")
                                    view_clear = gr.Button("Clear the view")
                            gr.Markdown("Leave one empty and the model decides. Pick several and you get one image of each, "
                                        "with the same seed.\n\nIf the angle doesn't take, the prompt is working against it. **Top down** works best with "
                                        "someone lying down or standing. **Underneath** needs them standing. **Looking down (own eyes)** writes a whole prompt to edit. "
                                        "Keep it about \"my\" body: describing a person turns the camera around.")
                        with gr.Accordion("Randomizer", open=False):
                            subject = gr.Radio(dice.SUBJECTS, value=dice.WOMAN, label="Make it about")
                            parts = gr.CheckboxGroup(dice.PARTS, value=dice.USUAL, label="Shuffle these",
                                                     info="Untick something you like and it stays the same on the next roll.")
                            bare = gr.Radio(dice.BARE, value=dice.BARE[0], label="18+ look", visible=False,
                                            info="Used when Outfit is shuffled.")
                            dice_go = gr.Button("Make random images", variant="primary")
                            gr.Markdown("Every image is different. Set **How many** below first. The **Random** button above "
                                        "writes one prompt so you can edit it.\n\nYou can also write these in any prompt, and "
                                        "each image gets its own pick: " + " ".join(f"`[{name}]`" for name in dice.OWN[:11])
                                        + ", plus `[lingerie]` `[topless]` `[nude]` in 18+ mode.")
                            with gr.Accordion("Add your own words", open=False):
                                mine_for = gr.Dropdown(dice.OWN, value=dice.OWN[0], label="For")
                                mine_text = gr.Textbox(label="One per line", lines=5, max_lines=14,
                                                       info="For body, write it the way it comes before the age: curvy, very busty",
                                                       value=act.my_words_shown(dice.OWN[0])[0],
                                                       placeholder="a rooftop bar at night\na small boat at sunrise")
                                mine_only = gr.Checkbox(label="Use only mine, not the built-in ones",
                                                        value=act.my_words_shown(dice.OWN[0])[1])
                                mine_save = gr.Button("Save my words")
                        with gr.Accordion("Pose", open=False):
                            pose = gr.Dropdown(poses.names(), value=poses.NONE, label="Pose",
                                               info="The person copies this pose. Always uses Fast mode. Describe the same "
                                                    "pose in words too.")
                            with gr.Row(visible=False) as pose_row:
                                figure = gr.Image(label="Pose", interactive=False, height=230, buttons=[], min_width=160)
                                with gr.Column(min_width=160):
                                    flip = gr.Checkbox(label="Flip left and right")
                                    strict = gr.Slider(0.5, 1, value=0.8, step=0.05, label="How closely to follow it",
                                                       info="Lower it if the image looks stiff.")
                        with gr.Group():
                            who = gr.Dropdown(
                                act.names(), value=act.NOBODY, label="Character",
                                info="Adds their look to every image, so you only describe the scene. "
                                     "Fast mode keeps a face steadier.",
                            )
                            with gr.Accordion("Create or edit a character", open=False):
                                gender = gr.Radio(people.GENDERS, value=people.WOMAN, label="Gender")
                                pick = dict(value=people.ANY, allow_custom_value=True, min_width=120)
                                with gr.Row():
                                    body = gr.Dropdown([people.ANY, *people.BODIES], label="Body type", **pick)
                                    bust = gr.Dropdown([people.ANY, *people.BUSTS], label="Bust size", **pick)
                                with gr.Row():
                                    hips = gr.Dropdown([people.ANY, *people.HIPS], label="Hips", **pick)
                                    heritage = gr.Dropdown([people.ANY, *people.HERITAGE], label="Background", **pick)
                                with gr.Row():
                                    hair = gr.Dropdown([people.ANY, *people.HAIR], label="Hair", **pick)
                                    hair_colour = gr.Dropdown([people.ANY, *people.HAIR_COLOURS], label="Hair colour", **pick)
                                with gr.Row():
                                    eyes = gr.Dropdown([people.ANY, *people.EYES], label="Eyes", **pick)
                                    skin = gr.Dropdown([people.ANY, *people.SKIN], label="Skin", **pick)
                                age = gr.Slider(people.YOUNGEST, 80, value=28, step=1, label="Age")
                                extras = gr.CheckboxGroup(people.EXTRAS, label="Details")
                                with gr.Row():
                                    describe_go = gr.Button("Write the description", variant="primary")
                                    surprise_go = gr.Button("Surprise me")
                                name = gr.Textbox(label="Name", max_lines=1)
                                look = gr.Textbox(
                                    label="How they look", lines=4, max_lines=8,
                                    placeholder="28-year-old woman, oval face, high cheekbones, dark brown almond "
                                                "eyes, small mole under the left eye, long straight black hair...",
                                    info="Filled in by the button above. Edit it as you like, and keep an adult age. "
                                         "Leave out clothes, pose and place.",
                                )
                                with gr.Row():
                                    save_who = gr.Button("Save character")
                                    delete_who = gr.Button("Delete character")
                        keep = gr.Checkbox(
                            label="Start from the selected image",
                            info="Keeps the person, pose and place of the image you clicked, then applies your description.",
                        )
                        change = gr.Slider(
                            20, 90, value=70, step=5, label="How much to change (%)", visible=False,
                            info="40 for small touches, 60 to keep the colours, 80 for new clothes or colours.",
                        )
                        with gr.Accordion("Advanced", open=False):
                            negative = gr.Textbox(
                                DEFAULT_NEGATIVE, label="Keep out of the image", lines=2,
                                info="Used by Accurate, and by other models when prompt strength is above 1.")
                            # The limits never change: a page left open over a restart would otherwise send values the
                            # freshly started app rejects.
                            steps = gr.Slider(4, 50, value=MODES["Accurate"].steps, step=1, label="Steps",
                                              info="Accurate needs about 36. Fast about 9. DMD2 models 8.")
                            guidance = gr.Slider(
                                0, 7, value=MODES["Accurate"].guidance, step=0.5, label="Prompt strength",
                                info="Accurate: 3 to 5. DMD2 models: 1, or 1.5 at most. Other SDXL models: 4 to 6.",
                            )
                            sampler = gr.Dropdown(checkpoints.SAMPLERS, value="LCM", label="Sampler", visible=False,
                                                  info="Saved for this model. DMD2 models need LCM.")
                            with gr.Row():
                                seed = gr.Number(label="Seed", precision=0, minimum=0)
                                lock = gr.Checkbox(label="Keep this seed",
                                                   info="Same seed and settings give the same image.")
                        with gr.Accordion("Get more models", open=False):
                            gr.Markdown("SDXL and SD 1.5 checkpoints from CivitAI, including Illustrious and Pony ones. "
                                        "The DMD2 ones make a 1024 × 1024 image in about the time Fast takes.")
                            offers = gr.Markdown(act.offers_text())
                            with gr.Row():
                                offer_buttons = [gr.Button(f"Download {offer.name}", min_width=160)
                                                 for offer in checkpoints.OFFERS]
                            link = gr.Textbox(label="Or paste a CivitAI link",
                                              placeholder="https://civitai.com/models/12345?modelVersionId=67890",
                                              info="SDXL, Illustrious, Pony, NoobAI or SD 1.5 checkpoints. Or put a .safetensors "
                                                   "file in the models folder and click ↻ next to Model.")
                            with gr.Row():
                                link_go = gr.Button("Download", variant="primary", min_width=100)
                                download_stop = gr.Button("Stop download", min_width=100)
                                models_folder = gr.Button("Open models folder", min_width=100)
                            download_note = gr.Markdown("")
                            civitai_key = gr.Textbox(store.settings().get("civitai_key", ""), type="password",
                                                     label="CivitAI API key (only if a download asks you to log in)",
                                                     info="civitai.com → your picture → Settings → API Keys. "
                                                          "Kept on this computer only.")
                        with gr.Accordion("Settings", open=False):
                            browser = gr.Dropdown(
                                browsers, value=browser_now if browser_now in browsers else store.DEFAULT_BROWSER,
                                label="Open SinForge in", info="Used the next time you start it.",
                            )
                            place = gr.Textbox(str(store.images_folder()), label="Save images in", lines=1, max_lines=1,
                                               info="Every image is saved here by itself. 18+ ones go in their own folder, never inside OneDrive.")
                            pick_place = gr.Button("Choose folder")
                            icon = gr.Button("Put an icon on my desktop")
                            gr.Markdown(card.describe(MODELS, LEVEL))
                            better = gr.Button(f"Get the {LEVEL.name} for this card",
                                               visible=not card.has_best(MODELS, LEVEL))
                            with gr.Row():
                                update_go = gr.Button("Install the update", variant="primary", visible=False)
                                update_file = gr.UploadButton("Update from a file", file_types=[".zip"],
                                                              file_count="single")
                            with gr.Row():
                                updates = gr.Button(f"Check for updates (you have {store.VERSION})")
                                fresh = gr.Button("Restart SinForge", elem_id="restart")
                    with gr.Column(scale=7, min_width=420):
                        with gr.Column(elem_id="strip"):
                            status = gr.Markdown("Ready.", elem_id="status")
                            gr.HTML(METER, padding=False)
                        with gr.Column(elem_id="stage"):
                            gallery = gr.Gallery(label="Images", columns=3, height=640, object_fit="contain",
                                                 preview=False, format="png", interactive=False, buttons=["fullscreen"])
                            gr.HTML(SKETCH, padding=False)
                            showing = gr.Number(-1, visible=False)
                        with gr.Row():
                            like = gr.Button("★ Star", min_width=80)
                            toss = gr.Button("Delete", min_width=80)
                            sweep = gr.Button("Bin the rest", min_width=80)
                            back = gr.Button("Undo", min_width=80)
                            forward = gr.Button("Redo", min_width=80)
                        with gr.Column(visible=False, elem_id="sweep") as sweep_panel:
                            sweep_question = gr.Markdown()
                            with gr.Row():
                                sweep_yes = gr.Button("Move to Recycle Bin", variant="primary")
                                sweep_no = gr.Button("Cancel")
                        with gr.Row():
                            again = gr.Button("Use its settings", min_width=120)
                            part = gr.Button("Change part of it", min_width=120)
                            upload = gr.UploadButton("Upload a photo", file_types=["image"], file_count="single", min_width=120)
                        with gr.Row():
                            earlier = gr.Button("Show recent images", min_width=120)
                            folder = gr.Button("Open image folder", min_width=120)
                        with gr.Accordion("Find images", open=False):
                            seek = gr.Textbox(label="Words in the description", max_lines=1, placeholder="ramen rain night")
                            with gr.Row():
                                seek_who = gr.Dropdown([act.ANYONE, *act.names()[1:]], value=act.ANYONE, label="Character")
                                seek_when = gr.Dropdown(list(act.WHEN), value="Any time", label="Made")
                            with gr.Row():
                                only_stars = gr.Checkbox(label="Starred only", min_width=120)
                                look_up = gr.Button("Find", variant="primary", min_width=120)
                        with gr.Accordion("Details", open=False):
                            info_box = gr.Markdown("Click an image to see its details.", elem_id="details")
                        with gr.Accordion("Make it bigger", open=False):
                            with gr.Row():
                                scale = gr.Radio(["2×", "4×"], value="2×", label="Enlarge",
                                                 info="Sharper and bigger, same picture. 4× is for print and merch. Enlarge the original, not an enlarged copy.")
                                grow = gr.Button("Enlarge selected", variant="primary")
                            better = gr.Button("Refine selected (redraws fine detail, a little bigger)")
                        with gr.Accordion("Cut out or extend", open=False):
                            cut = gr.Button("Cut out the background (transparent PNG)")
                            with gr.Row():
                                shape = gr.Dropdown(list(act.SHAPES), value=next(iter(act.SHAPES)), label="Extend to")
                                place_in = gr.Radio(list(act.PLACES), value="Middle", label="Keep the original on the")
                            more = gr.Textbox(label="What to add in the new area (optional)", max_lines=2,
                                              placeholder="more neon signs and wet road")
                            stretch = gr.Button("Extend the image", variant="primary")
                        with gr.Accordion("Make a video", open=False):
                            motion = gr.Textbox(label="What should move", lines=3, max_lines=12,
                                                info="For 30 seconds or 1 minute, put one move on each line: each 5-second "
                                                     "part uses the next line. Simple moves join up best.",
                                                placeholder="Steam rises from the pot, the lanterns sway, slow zoom in")
                            with gr.Row():
                                video_length = gr.Radio(video.CHOICES, value="3 seconds", label="Length")
                                video_quality = gr.Radio(list(video.QUALITY), value="Quick", label="Quality",
                                                         info="Best is sharper and moves more naturally.")
                            with gr.Row():
                                shoot = gr.Button("Make a video of the selected image", variant="primary", scale=2)
                                longer = gr.Button("Add 5 seconds to this video", scale=1)
                            clip = gr.Video(label="Video", interactive=False, height=420, autoplay=True, loop=True)
                            clip_info = gr.Markdown()
                            gr.Markdown("3 seconds at Quick takes about 1.5 minutes, 5 seconds at Best about 4. 1 minute is twelve 5-second "
                                        "parts: about 20 minutes at Quick, 45 at Best. The person and outfit slowly drift over a "
                                        "long video. No sound. Saved in the Videos folder. 18+ images can't be used.")
                        with gr.Accordion("Add text", open=False):
                            text = gr.Textbox(label="Text", lines=2, max_lines=5, placeholder="TOKYO AT NIGHT")
                            with gr.Row():
                                font = gr.Dropdown(list(fonts), value=lettering.favourite(fonts), label="Font")
                                spot = gr.Dropdown(lettering.PLACES, value="Bottom left", label="Position")
                            with gr.Row():
                                letter_size = gr.Slider(4, 50, value=16, step=1, label="Size")
                                outline_width = gr.Slider(0, 20, value=8, step=1, label="Outline")
                                glow_size = gr.Slider(0, 60, value=0, step=5, label="Glow")
                            with gr.Row():
                                fill = gr.ColorPicker("#ffffff", label="Text colour")
                                outline = gr.ColorPicker("#000000", label="Outline colour")
                                glow = gr.ColorPicker("#f43f5e", label="Glow colour")
                            capitals = gr.Checkbox(label="ALL CAPITALS")
                            text_view = gr.Image(label="Preview", interactive=False, height=380, buttons=[])
                            with gr.Row():
                                write = gr.Button("Save with text", variant="primary")
                                own_font = gr.UploadButton("Add your own font", file_types=[".ttf", ".otf", ".ttc"])
                        with gr.Accordion("Change part of an image", open=False) as edit_panel:
                            editor = gr.ImageMask(
                                label="Paint over the part to change. Don't paint the face if you want to keep it.",
                                type="pil", sources=(), transforms=(), layers=False, height=620,
                                brush=gr.Brush(default_size=60, colors=[("#f43f5e", 0.6)], color_mode="fixed"),
                            )
                            read_painting = editor.convert_and_format_image
                            editor.convert_and_format_image = lambda *args, **options: store.patiently(
                                lambda: read_painting(*args, **options))
                            task = gr.Radio(
                                [act.REPLACE, act.SHARPEN], value=act.REPLACE, label="What to do with the painted part",
                                info="Sharpen zooms in and redraws small areas. Use it on faces and hands.",
                            )
                            words = gr.Textbox(
                                label="Describe the finished image", lines=4, max_lines=10,
                                info="This starts as the original description. Change only the words for the new part, "
                                     "such as black jacket to red jacket.",
                            )
                            with gr.Row():
                                amount = gr.Slider(20, 100, value=90, step=5, label="How much to change it (%)",
                                                   info="80 keeps the shape, 100 starts that part fresh.")
                                versions = gr.Slider(1, 4, value=1, step=1, label="Versions",
                                                     info="Each one uses a new seed.")
                            apply = gr.Button("Apply change", variant="primary")

                quiet = dict(show_progress="hidden")
                view = [angle, facing, stance, framing, lens]
            with gr.Tab("Voice", id="voice"):
                with gr.Column(visible=not voice.ready()) as voice_setup_box:
                    gr.Markdown("### Voice\nTurn scripts into speech on this PC: ready-made voices, a voice you "
                                "describe, or a copy of your own voice. It needs a one-time setup of about 3 GB. "
                                "Each kind of voice then downloads its model (about 4.5 GB) the first time.")
                    voice_install = gr.Button("Set up voice", variant="primary")
                    voice_install_note = gr.Markdown("")
                with gr.Row(equal_height=False, visible=voice.ready()) as voice_box:
                    with gr.Column(scale=5, min_width=360):
                        voice_script = gr.Textbox(
                            label="Script", lines=10, max_lines=30, elem_id="voice-script",
                            placeholder="Welcome back to IRL University. Today we're talking about keeping your "
                                        "phone cool on a long summer stream...",
                            info="Any length. Long scripts are read in parts and joined, with a pause between "
                                 "paragraphs.")
                        with gr.Row():
                            voice_language = gr.Dropdown(voice.LANGUAGES, value="Auto", label="Language")
                            voice_speed = gr.Slider(0.8, 1.25, value=1.0, step=0.05, label="Speed")
                        voice_kind = gr.Radio(voice.KINDS, value=voice.KINDS[0], label="Voice")
                        with gr.Group(visible=True) as voice_preset_box:
                            voice_speaker = gr.Dropdown(list(voice.SPEAKERS), value=next(iter(voice.SPEAKERS)),
                                                        label="Ready-made voice",
                                                        info="Each speaks every language; its own language "
                                                             "sounds most natural.")
                            voice_style = gr.Textbox(label="How to say it (optional)",
                                                     placeholder="excited and fast / soft whisper / calm narrator")
                        with gr.Group(visible=False) as voice_design_box:
                            voice_describe = gr.Textbox(
                                label="Describe the voice", lines=2,
                                placeholder="Calm, warm female narrator in her thirties with a slight Japanese "
                                            "accent, speaking slowly",
                                info="A long script keeps one voice: the rest copies the first part.")
                        with gr.Group(visible=False) as voice_clone_box:
                            voice_clip = gr.Audio(label="A clip of the voice (5 to 20 seconds of clear talking)",
                                                  type="filepath", sources=["upload", "microphone"])
                            voice_clip_words = gr.Textbox(label="What is said in the clip (optional)",
                                                          info="Typing it makes the copy sound closer.")
                            voice_consent = gr.Checkbox(
                                label="This is my voice, or the person agreed to their voice being copied",
                                info="Don't copy anyone's voice without their permission.")
                        with gr.Group(visible=False) as voice_saved_box:
                            voice_saved_pick = gr.Dropdown(voice.saved_names(), label="Saved voice", value=None)
                            voice_delete = gr.Button("Delete this saved voice", size="sm")
                        with gr.Row():
                            voice_name = gr.Textbox(label="Save this voice as", placeholder="Warm narrator",
                                                    scale=3)
                            voice_keep = gr.Button("Save voice", scale=1, min_width=100)
                        with gr.Row():
                            voice_go = gr.Button("Make it", variant="primary", scale=3)
                            voice_halt = gr.Button("Stop", scale=1, min_width=80)
                    with gr.Column(scale=7, min_width=420):
                        voice_note = gr.Markdown("Ready.")
                        voice_out = gr.Audio(label="Result", type="filepath", interactive=False)
                        gr.Markdown("Saved next to General and Videos in a Voice folder, as MP3 and WAV. Scripts that "
                                    "mention anyone under 18 are refused. While an image or video is being made, "
                                    "the voice model steps aside to free the graphics card.")
                        voice_designed = gr.State(None)
        form = [prompt, who, style, size, mode, count, adult, keep, change, negative, steps, guidance,
                seed, lock, pose, flip, strict, bare, *view, history, chosen]
        shown = [gallery, history, chosen, status]
        line = [queue_panel, queue_list]
        # Everything that uses the graphics card takes turns.
        card = dict(concurrency_id="gpu", concurrency_limit=1, **quiet)
        snapshot = dict(fn=act.remember, inputs=[history, chosen, past], outputs=[past, future], **quiet)

        # Prompt maker and Voice
        idea_go.click(act.prompt_made, [idea, idea_file, mode, adult, idea_length, who],
                      [prompt, negative, motion, idea_note], **card)
        voice_install.click(act.voice_set_up, None, [voice_install_note, voice_setup_box, voice_box],
                            concurrency_id="download", concurrency_limit=1, **quiet)
        voice_kind.change(act.voice_kind_chosen, voice_kind,
                          [voice_preset_box, voice_design_box, voice_clone_box, voice_saved_box], **quiet)
        voice_go.click(act.voice_make,
                       [voice_script, voice_kind, voice_speaker, voice_style, voice_describe, voice_clip,
                        voice_clip_words, voice_consent, voice_saved_pick, voice_language, voice_speed, adult],
                       [voice_out, voice_note, voice_designed], **card)
        voice_halt.click(act.voice_stop, None, voice_note, queue=False)
        voice_keep.click(act.voice_saved, [voice_name, voice_kind, voice_clip, voice_clip_words, voice_consent,
                                           voice_designed], [voice_saved_pick, voice_note], **quiet)
        voice_delete.click(act.voice_deleted, voice_saved_pick, [voice_saved_pick, voice_note], **quiet)
        hide.click(lambda: (act.voice_stop() and None, "Ready."), None, [voice_out, voice_note], queue=False)

        kept, dealt, last_clip = gr.State({}), gr.State([]), gr.State(None)
        rolling = [subject, parts, kept, adult, bare, who, style, pose, *view[:4]]
        working = [
            go.click(**snapshot).then(act.generate, form, [gallery, history, chosen, seed, status], **card),
            dice_go.click(**snapshot).then(act.deal, [*rolling, count], [dealt, kept], **quiet).then(
                act.generate_dealt, [dealt, *form], [gallery, history, chosen, seed, status], **card),
            queue_go.click(**snapshot).then(act.queue_run, history, [*shown, *line], **card),
            better.click(**snapshot).then(act.refine, [history, chosen], shown, **card),
            grow.click(**snapshot).then(act.enlarge, [history, chosen, scale], shown, **card),
            stretch.click(**snapshot).then(act.extend, [history, chosen, shape, place_in, more], shown, **card),
            cut.click(**snapshot).then(act.cut_out, [history, chosen], shown, **card),
            shoot.click(act.film, [history, chosen, motion, video_length, video_quality], [clip, status, last_clip, clip_info],
                        **card),
            longer.click(act.film_more, [last_clip, motion, video_quality], [clip, status, last_clip, clip_info], **card),
            apply.click(**snapshot).then(
                act.edit_applied, [task, editor, words, amount, versions, mode, adult, edit_source, history],
                shown, **card),
        ]
        halt.click(act.engine.stop, queue=False)
        later.click(act.queue_add, form, [*line, status], **quiet)
        queue_back.click(lambda: act.queue_drop(False), None, line, **quiet)
        queue_empty.click(lambda: act.queue_drop(True), None, line, **quiet)
        own_eyes.click(lambda on: (views.own_eyes(on), act.NOBODY, *[[]] * len(view)), adult, [prompt, who, *view], **quiet)
        view_clear.click(lambda: [[]] * len(view), None, view, **quiet)
        spark.click(act.random_prompt, rolling, [prompt, kept], **quiet)
        adult.change(lambda on: gr.update(visible=on), adult, bare, **quiet)
        mine_for.change(act.my_words_shown, mine_for, [mine_text, mine_only], **quiet)
        mine_save.click(act.my_words_saved, [mine_for, mine_text, mine_only], status, **quiet)
        mode.input(act.model_chosen, mode, [steps, guidance, negative, sampler], **quiet)
        guidance.input(act.strength_changed, [mode, guidance], negative, **quiet)
        sampler.input(act.sampler_chosen, [mode, sampler], status, **quiet)
        look_again.click(act.models_looked_up, mode, [mode, download_note, offers], **quiet).then(
            act.model_chosen, mode, [steps, guidance, negative, sampler], **quiet)
        fetching = dict(concurrency_id="download", concurrency_limit=1, **quiet)
        for index, button in enumerate(offer_buttons):
            button.click(lambda mode, index=index: (yield from act.get_offer(index, mode)), mode,
                         [mode, download_note, offers], **fetching)
        link_go.click(act.get_link, [link, mode], [mode, download_note, offers], **fetching)
        download_stop.click(act.download_halt.set, queue=False)
        models_folder.click(act.open_models_folder)
        civitai_key.blur(act.civitai_key_saved, civitai_key, download_note, **quiet)
        keep.change(lambda on: gr.update(visible=on), keep, change, **quiet)

        gallery.select(picked_index(gr), None, chosen)
        gallery.preview_close(lambda: None, None, chosen, **quiet)
        # The gallery ignores being told to show something it was told before, so make sure by hand.
        gr.on([gallery.change, chosen.change], lambda number: -1 if number is None else number, chosen, showing,
              queue=False, **quiet).then(
            None, showing, None, js=MATCH_SELECTION)
        gr.on([gallery.change, chosen.change], act.details, [history, chosen], info_box, **quiet)
        hide.click(lambda: "Click an image to see its details.", None, info_box, **quiet)
        updates.click(act.check_updates, None, [status, update_go], **quiet)
        update_go.click(act.update_online, None, [status, update_go], **quiet)
        update_file.upload(act.update_from_file, update_file, status, **quiet)
        better.click(act.get_better_models, None, [status, better], concurrency_id="download", concurrency_limit=1, **quiet)
        like.click(act.star, [history, chosen], [gallery, status], **quiet)
        toss.click(act.delete, [history, chosen], shown, **quiet)
        sweep.click(act.sweep_ask, history, [sweep_panel, sweep_question, sweep_list, status], **quiet)
        sweep_yes.click(act.sweep_do, [history, sweep_list],
                        [gallery, history, chosen, sweep_panel, sweep_list, status], **quiet)
        sweep_no.click(lambda: (gr.update(visible=False), []), None, [sweep_panel, sweep_list], **quiet)
        again.click(act.reuse, [history, chosen],
                    [prompt, who, style, size, mode, adult, keep, negative, steps, guidance, seed, lock, count,
                     pose, flip, strict, *view, status],
                    **quiet)
        part.click(act.edit_opened, [history, chosen], [edit_panel, editor, task, words, edit_source, status], **quiet)
        task.change(act.task_chosen, task, [amount, words], **quiet)
        stacks = [history, chosen, past, future]
        back.click(act.undo, stacks, [gallery, history, chosen, prompt, status, past, future], concurrency_id="gpu", **quiet)
        forward.click(act.redo, stacks, [gallery, history, chosen, prompt, status, past, future], concurrency_id="gpu", **quiet)
        earlier.click(**snapshot).then(act.load_recent, adult, shown, **quiet)
        gr.on([look_up.click, seek.submit], **snapshot).then(
            act.find, [adult, seek, seek_who, seek_when, only_stars], shown, **quiet)
        gr.on([pose.change, flip.change, size.change], act.pose_shown, [pose, flip, size], [pose_row, figure], **quiet)
        upload.upload(**snapshot).then(act.photo_added, [upload, history], [gallery, history, chosen, keep, status], **quiet)
        folder.click(act.open_folder, adult)

        lettered = [history, chosen, text, capitals, font, letter_size, spot, fill, outline, outline_width, glow, glow_size]
        gr.on([control.change for control in lettered[1:]], act.text_preview, lettered, text_view,
              trigger_mode="always_last", **quiet)
        write.click(**snapshot).then(act.text_saved, lettered, shown, **quiet)
        own_font.upload(act.font_added, own_font, [font, status], **quiet)

        hide.click(
            act.hide_adult, None,
            [gallery, history, chosen, past, future, prompt, adult, editor, words, edit_source, text, text_view,
             sweep_panel, sweep_list, style, keep, kept, dealt, mine_for, mine_text, *line, status],
            cancels=working, queue=False, **quiet)

        looks = [age, heritage, body, bust, hips, skin, eyes, hair, hair_colour, extras]
        gender.change(lambda g: gr.update(visible=people.has_bust(g)), gender, bust, **quiet)
        describe_go.click(people.describe, [gender, *looks], look, **quiet)
        surprise_go.click(people.surprise, gender, looks, **quiet).then(people.describe, [gender, *looks], look, **quiet)
        who.change(act.character_chosen, who, [name, look], **quiet)
        save_who.click(act.character_saved, [name, look], [who, status], **quiet)
        delete_who.click(act.character_deleted, name, [who, status], **quiet)
        browser.input(act.browser_changed, browser, status, **quiet)
        place.submit(lambda text: act.folder_changed(text, allow), place, [place, status], **quiet)
        pick_place.click(lambda: act.folder_picked(allow), None, [place, status], **quiet)
        fresh.click(act.restart, None, status, **quiet)
        icon.click(act.desktop_icon, None, status, **quiet)
        # A refreshed page should show what was saved since the app started.
        app.load(lambda: (gr.update(choices=act.names()), gr.update(choices=[act.ANYONE, *act.names()[1:]]),
                          *act.queue_view()), None, [who, seek_who, *line], **quiet)
    return app


def picked_index(gr):
    def chosen_index(event: gr.SelectData):
        return event.index

    return chosen_index


def main():
    url = already_open()
    if url:
        print("SinForge is already running. Opening it in the browser.")
        store.open_page(url)
        return
    updater.refresh_libraries()  # only does something right after an update

    import gradio as gr

    import actions

    if actions.engine.device != "cuda" and not os.environ.get("IMAGE_STUDIO_ALLOW_CPU"):
        raise SystemExit("No NVIDIA graphics card was found. Update the NVIDIA driver, then run setup again.")
    theme = gr.themes.Base(
        primary_hue="rose", neutral_hue="zinc", radius_size="md",
        font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"],
    )
    try:
        store.rename_from_image_studio()
    except OSError as error:
        print(f"Couldn't finish moving images from the old Image Studio folders: {error}")
    folder = store.images_folder()
    try:
        store.prepare_images_folder(folder)
    except OSError:  # for example, an external drive that isn't plugged in
        print(f"Can't use {folder}. Saving in {store.default_folder()} instead.")
        folder = store.choose_folder("")
        store.prepare_images_folder(folder)
    app = build(gr, actions)
    server, url, _ = app.launch(
        server_name="127.0.0.1", share=False, inbrowser=False, prevent_thread_lock=True,
        allowed_paths=[str(folder), str(store.adult_folder())], theme=theme, css=CSS, js=PAGE_SCRIPT,
    )
    server.add_api_route("/image-studio/progress", actions.progress)
    server.router.routes.insert(0, server.router.routes.pop())  # ahead of Gradio's own catch-all
    if not os.environ.get("IMAGE_STUDIO_NO_BROWSER"):
        store.open_page(url)
    app.block_thread()


def show_problem(message: str):
    """The black window may be minimised, so also say it in a normal message box."""
    print(message, file=sys.stderr)
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "SinForge", 0x10)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as stop:
        if stop.code:
            show_problem(str(stop.code))
            sys.exit(1)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        import traceback

        traceback.print_exc()
        show_problem(f"SinForge couldn't start: {error}")
        sys.exit(1)
