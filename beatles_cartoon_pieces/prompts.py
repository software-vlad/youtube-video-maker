#!/usr/bin/env python3
"""
Beatles 12-Minute YouTube Video — 10-Agent Master Prompt Generator (Pop-Art Edition)
Interactive 1-by-1 Terminal Delivery + Full Scrollback Clear (3x)

Uses `beatles_assets.py` for exact 2x-supersampled Beatle caricatures, bodies,
instruments, and massive pop-art typography, paired with vibrant animated
concert/psychedelic backgrounds (NO boring plain white paper aesthetic!).

Default mode:
  python3 beatles_10_clip_prompts.py
    -> Clears terminal & scrollback 3x, prints Clip 1 prompt, waits for ENTER,
       clears 3x, prints Clip 2 prompt, etc., through Clip 10!

Optional flags:
  python3 beatles_10_clip_prompts.py --clip 4   # Print only Clip 4
  python3 beatles_10_clip_prompts.py --all      # Print all 10 without pausing
  python3 beatles_10_clip_prompts.py --save     # Save clip_01..10.txt in ./beatles_prompts/
"""

import argparse
import os
import sys

# ==============================================================================
# 1. GLOBAL TECHNICAL, PERFORMANCE & ASSET INTEGRATION SPEC (UPPERCASE)
# ==============================================================================
CLIP_DURATION_SEC = 72
CLIP_FPS = 30
CLIP_TOTAL_FRAMES = CLIP_DURATION_SEC * CLIP_FPS  # 2,160 frames/clip (10 clips = 12:00)
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720

TECH_AND_PERF_SPEC = f"""
MANDATORY TECHNICAL, ASSET & PERFORMANCE PIPELINE (NO SLOW BOTTLENECKS):
1. Asset Library Integration (`import beatles_assets as ba`):
   - DO NOT redraw generic stick figures! Import `beatles_assets as ba` in your script.
   - Pre-create all 4 Beatle heads (`ba.create_beatle_head('john'|'paul'|'george'|'ringo', era='mod'|'pepper', expr='happy'|'sing', size=150)`), guitars (`ba.create_guitar_sprite('rickenbacker'|'hofner_lefty'|'gretsch')`), and drum kit (`ba.create_drum_kit_sprite()`) ONCE at startup.
   - Animate all 4 Beatles at 30 FPS with `ba.draw_beatle_character(...)` (squash-and-stretch jumping, strumming, Chelsea boots, Mod suits & Sgt. Pepper uniforms!).
   - Render MASSIVE kinetic headlines with `ba.make_big_headline(text, font_size=72..96, ...)` and pill labels with `ba.make_pill_label(...)` ONCE at startup, and composite with `ba.blit_bgra(...)`.
2. Resolution & Exact Length: {VIDEO_WIDTH}x{VIDEO_HEIGHT} (720p HD), {CLIP_FPS} FPS, {CLIP_DURATION_SEC} seconds exact ({CLIP_TOTAL_FRAMES} frames).
3. Zero-Bottleneck Frame Loop:
   - Pre-build your static background base `(720, 1280, 3)` `uint8` array at startup (`np.copyto(frame, bg_base)` per frame), then layer fast OpenCV animated background effects (sweeping spotlight cones, pulsing radial bursts, scrolling speed-lines, or sine-wave ribbons) before drawing characters!
   - NEVER call `PIL.ImageFont` inside the {CLIP_TOTAL_FRAMES}-frame loop.
4. Direct FFmpeg Pipe & Small, Zero-Black-Screen MP4 Output:
   - Pipe raw `bgr24` frames directly to `ffmpeg` stdin:
     `ffmpeg -y -f rawvideo -vcodec rawvideo -s {VIDEO_WIDTH}x{VIDEO_HEIGHT} -pix_fmt bgr24 -r {CLIP_FPS} -i - -c:v libx264 -profile:v baseline -level 3.1 -preset medium -crf 28 -g 60 -pix_fmt yuv420p -movflags +faststart <output_clip.mp4>`
   - `profile:v baseline -level 3.1` + `yuv420p` + `+faststart` + `-g 60` guarantees small file size (~4–8 MB) AND zero black-screen playback in any browser or YouTube editor.
5. Mandatory Verification Before Returning:
   - Run `ffprobe` (`profile=Constrained Baseline`, `level=31`, `pix_fmt=yuv420p`, `nb_frames={CLIP_TOTAL_FRAMES}`).
   - Extract 3 frames from the finished `.mp4` (`ffmpeg -ss 12/36/62 -frames:v 1`) and visually inspect them to confirm rich animated backgrounds, crisp Beatle faces, massive readable headlines, and zero black frames.
"""

# ==============================================================================
# 2. NEW SHARED VISUAL STYLE: ELECTRIC POP-ART / PSYCHEDELIC CONCERT POSTER
# ==============================================================================
SHARED_VISUAL_STYLE = r"""
EXACT SHARED VISUAL STYLE — "ELECTRIC POP-ART & PSYCHEDELIC CONCERT POSTER" (NO BORING WHITE PAPER!):
- Vibe: High-voltage, colorful, museum-grade animated concert poster! Think *Yellow Submarine* + *Spider-Verse* pop-art energy + *Toon* kinetic typography.
- Animated Backgrounds (NEVER plain white!): Every clip has a rich, deep or vibrant colored backdrop with **constant background motion** (sweeping semi-transparent neon spotlight beams, pulsing comic halftone dots, rotating sunburst rays, scrolling cityscapes/speed-lines, or glowing equalizer bars).
- Stage Floor (`y=615..720`): Bold dark-navy/charcoal or neon-trimmed stage deck with glowing rim lights soP1+r436F=323536\P1+r6B75=1B4F41\P1+r6B64=1B4F42\P1+r6B72=1B4F43\P1+r6B6C=1B4F44\P1+r2332=1B5B313B3248\P1+r2334=1B5B313B3244\P1+r2569=1B5B313B3243\P1+r2A37=1B5B313B3246\P1+r6B31=1B4F50\P1$r2 q\ the 4 Beatles pop off the screen with 100% contrast!
- MASSIVE Kinetic Typography:
  * Slam-in **72pt–96pt** `ba.make_big_headline(...)` titles with thick `8px` black outlines and vibrant neon offset shadows (Magenta, Electric Cyan, Sunny Yellow) that scale-bounce (`scale = 1.0 + 0.12*sin(t*8)`) on impact!
  * Giant animated counters (`73,000,000!`, `292 SHOWS!`, `TRACK 30/30!`) and spiky comic starbursts (`*CLANG!*`, `*CRASH!*`, `*SHRED!*`, `*FLASH!*`).
- Dynamic Camera & Energy:
  * Simulate **camera beat-bounce / bass-shake** (`cam_dy = int(sin(t*24)*4)` on big drum/chord hits!) and **character close-up zoom-ins** (`scale=1.35`) during solo moments!
- Strict 5-Layer Order (every frame):
  1) Colored gradient/patterned backdrop + animated rays/spotlights/[?12;2$yspeed-lines
  2) Stage floor (`y=615`) + glowing rim lights + background props (amps, skyline, submarine, bus)
  3) Flying particles (lightning bolts, vinyl records, neon musical notes, flower petals, hearts)
  4) `ba.draw_beatle_character(...)` (with dark translucent ground shadows) + Ringo's drum kit
  5) Speech bubbles + Era pill (`x=175, y=42`) + MASSIVE Headline (`y=95`) + Bottom Caption (`y=672`) LAST on top!
"""

# ==============================================================================
# 3. THE 10 ULTRA-DETAILED, HIGH-ENERGY CLIP ASSIGNMENTS (72s EACH = 12:00)
# ==============================================================================
CLIPS = [
    {
        "num": 1,
        "time_range": "0:00 - 1:12",
        "title": "CLIP 1: THE CAVERN CLUB IGNITION (1961-1963)",
        "era_badge": "1961-1963 • LIVERPOOL",
        "filename": "beatles_clip_01_cavern_club.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (DEEP INDIGO CELLAR + NEON SPOTLIGHTS):
- Backdrop: Deep midnight-indigo brick cellar (`(48, 24, 22)` BGR) with dark-red brick archways (`(38, 32, 85)`) and **two sweeping golden/cyan spotlight cones** (`cv2.fillPoly` blended at 20% opacity) crisscrossing the stage from top corners!
- Stage Props: Glowing neon-orange `"CAVERN CLUB"` marquee sign at `(640, 185)` with blinking border bulbs, and two pulsing Vox AC30 amps (`x=115, y=565` and `x=1165, y=565`) that shake on every bass hit!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–12s (Explosive Intro Slam): MASSIVE headline `"LIVERPOOL 1961!"` (`86pt`, electric cyan + magenta shadow) slams down from `y=-80` to `y=95` with a 4-frame camera bass-shake! Ringo's Ludwig `"THE BEATLES"` drum kit drops onto center stage `(640, 560)` with a `*THUMP!*` comic burst.
- 12s–26s (The Fab Four Roll Call — Close-Up Zooms!): Each Beatle leaps onto stage and briefly zooms to `scale=1.3` with a glowing neon spotlight ring behind them as their giant name badge slams in: `"JOHN: RHYTHM"` (glasses glint!), `"PAUL: LEFTY BASS"`, `"GEORGE: LEAD"`, `"RINGO: DRUMS"`.
- 26s–46s (Basement Rock & Roll Frenzy): All 4 switch to `expr='sing'` and rock at max speed! Lightning bolts and neon `♪ ♫` notes erupt from the Vox amps. Ringo's cymbals flash bright yellow on every 2nd beat (`*CRASH!*`). Live counter at top-right ticks `"SHOW #1 -> #292!"`.
- 46s–60s (Crowd Wave): 6 colorful silhouette fans jump in a wave along `y=645` throwing `"LOVE ME DO!"` and heart particles!
- 60s–72s (Finale Freeze-Jump): All 4 Beatles launch into a synchronized sky-high jump (`jump_amp=90`) as golden sparks rain down and massive headline `"NEXT: BEATLEMANIA!"` flashes!
""",
    },
    {
        "num": 2,
        "time_range": "1:12 - 2:24",
        "title": "CLIP 2: BEATLEMANIA & ED SULLIVAN EXPLOSION (1964)",
        "era_badge": "FEB 1964 • NEW YORK",
        "filename": "beatles_clip_02_beatlemania.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (CRIMSON & GOLD POP-ART TV BROADCAST):
- Backdrop: Electric crimson-red & deep-purple radial sunburst (`(45, 25, 130)` to `(85, 35, 195)`) with rotating comic-book rays (`12` alternating wedges rotating slowly!) and **exploding white/yellow camera flash starbursts** every 0.6s!
- Frame Prop: Sleek chrome-silver 1964 TV bezel framing the action + glowing `"ON AIR • CBS"` red beacon blinking at `(1130, 44)`.

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–16s (73 Million Viewers Slam): MASSIVE headline `"73,000,000 VIEWERS!"` (`78pt`, sunny yellow + cyan shadow) ticks up from `0` to `73M`! All 4 Beatles in Mod suits do a synchronized snappy bow, then explode upward into a frantic dance!
- 16s–36s ("YEAH! YEAH! YEAH!" Shockwave): Every time John `(230)` and Paul `(470)` sing `"YEAH!"`, expanding concentric neon soundwave rings ripple outward from their mouths across the screen, shaking the TV frame! Ringo `(730)` hammers his drums with `"BAM!"` starbursts.
- 36s–56s (Billboard Top 5 Takeover): The 4 Beatles slide left (`x=140..720`) as **5 giant spinning Gold Vinyl Records** slam onto the right side (`x=1020`) labeled `#1` through `#5` (`"APRIL 1964: ALL TOP 5 SPOTS!"`).
- 56s–72s (Stadium Pandemonium): Confetti of newspaper headlines (`"BEATLEMANIA!"`) and screaming fan hearts fills the air behind the band as all 4 leap in unison!
""",
    },
    {
        "num": 3,
        "time_range": "2:24 - 3:36",
        "title": "CLIP 3: A HARD DAY'S NIGHT CHASE (1964)",
        "era_badge": "1964 • LONDON CHASE",
        "filename": "beatles_clip_03_hard_days_night.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (ELECTRIC COBALT COMIC SPEED-LINES):
- Backdrop: Vibrant electric-blue (`(185, 95, 25)`) pop-art canvas with **horizontal white & cyan comic-book speed-lines** streaking right-to-left at `650 px/s`, plus scrolling London street silhouettes (Big Ben, red double-decker bus, red phone booth)!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–14s (*CLANG!* Opening Chord): Screen flashes bright gold; MASSIVE `"*CLANG!*"` starburst + `"A HARD DAY'S NIGHT!"` (`74pt`) slams center! All 4 Beatles burst in from the left in **hyper-speed cartoon sprint cycles** chased by a tidal wave of 8 jumping fans!
- 14s–34s (Acrobatic Slapstick Hurdles): Giant cartoon obstacles (towering stack of fan mail, red fire hydrant, flying cameras) rocket in from the right; each Beatle performs a high-arcing somersault/vault over them with `"WHOA!"`, `"RUN!"`, and `"MY DRUMS!"` bubbles!
- 34s–54s (Runaway Train Car Jam): A sleek retro British Rail train car (`y=470..620`) slides under them! They bounce inside and jam—Ringo drumming on a leather suitcase, Paul & George harmonizing back-to-back, John leaning out the window!
- 54s–72s (Ramp Launch & Stage Pose): The train launches off a neon ramp; all 4 soar in slow-motion arcs and land in a blazing white spotlight in a superhero rock-star pose!
""",
    },
    {
        "num": 4,
        "time_range": "3:36 - 4:48",
        "title": "CLIP 4: ABBEY ROAD STUDIO LAB & REVOLVER (1966)",
        "era_badge": "1966 • ABBEY ROAD LAB",
        "filename": "beatles_clip_04_studio_lab.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (RETRO-FUTURISTIC PURPLE & ORANGE STUDIO LAB):
- Backdrop: Deep royal-purple (`(110, 35, 75)`) studio backdrop with **24 glowing neon rainbow Equalizer (EQ) bars** dancing along the bottom (`y=500..620`) and two giant spinning magnetic tape reels (`x=190, y=230` & `x=1090, y=230`)!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–16s (Studio Evolution): MASSIVE headline `"THE STUDIO ERA!"` (`80pt`) slams in. A cartoon stadium icon gets stamped with `"RETIRED!"` as the Beatles put on cool 1966 shades and transform into studio mad-scientists!
- 16s–36s (Tape Loops & Backward Guitar): John `(270)` feeds glowing neon-cyan tape ribbons backward into a giant spinning reel (`"BACKWARD SOLOS!"` pill). Paul `(520)` surfs/bounces on a giant spinning 12-inch vinyl LP (`r=80`)!
- 36s–56s (George's Sitar & Ringo's Loop): George `(790)` plays a **glowing orange Indian Sitar**, sending hypnotic concentric mandala rings floating upward (`"TOMORROW NEVER KNOWS"`). Ringo `(1050)` locks in a laser-tight drum loop (`"TICK-TOCK!"` neon flashes).
- 56s–72s (Sonic Boom): All 24 EQ bars erupt to full height as brass horns, violins, and psychedelic stars orbit the mixing console while all 4 Beatles jump in celebration!
""",
    },
    {
        "num": 5,
        "time_range": "4:48 - 6:00",
        "title": "CLIP 5: SGT. PEPPER'S NEON MARCHING BAND (1967)",
        "era_badge": "1967 • PEPPERLAND",
        "filename": "beatles_clip_05_sgt_pepper.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (TECHNICOLOR PSYCHEDELIC PINWHEEL):
- Backdrop: Vibrant swirling magenta, teal, and gold **Sgt. Pepper sunburst pinwheel** rotating continuously behind the stage, with a giant ornate `"SGT. PEPPER'S"` bass drum at `(640, 520)`!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–16s (The Technicolor Reveal): 4 colorful `*POOF!*` smoke clouds explode over the Beatles; they emerge in their **neon Sgt. Pepper uniforms** (`era='pepper'`: lime-green John, sky-blue Paul, coral-red George, purple Ringo + mustaches!) as MASSIVE `"SGT. PEPPER'S!"` (`82pt`) slams down!
- 16s–38s (High-Stepping Marching Parade): All 4 march in place with exaggerated high-knee kicks, waving shiny brass French horns & trumpets! Glowing song badges pop in: `"LUCY IN THE SKY"`, `"WITH A LITTLE HELP"`, `"WHEN I'M 64"`.
- 38s–56s (A Day in the Life Crescendo): Cartoon violins and cellos fly in from both sides as a giant `"ORCHESTRA CRESCENDO: 100%"` neon meter rockets to the top with screen-shake!
- 56s–72s (Flower-Power Explosion): Rainbow flower petals and golden stars burst outward behind the band as all 4 leap into an epic mid-air freeze-pose!
""",
    },
    {
        "num": 6,
        "time_range": "6:00 - 7:12",
        "title": "CLIP 6: YELLOW SUBMARINE & BLUE MEANIES (1968)",
        "era_badge": "1968 • SEA OF HOLES",
        "filename": "beatles_clip_06_yellow_sub.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (DEEP OCEAN TEAL + GLOWING CYAN WAVES):
- Backdrop: Deep sea-teal gradient (`(105, 75, 15)` to `(165, 125, 30)`) with rising glowing bubbles, 3 layers of parallax cyan/blue animated ocean waves (`y=520..630`), and a chunky **bright-yellow Cartoon Yellow Submarine** (`w=480, h=230`) bobbing with a spinning periscope and churning red propeller!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–18s (Dive into Pepperland!): The Yellow Submarine cruises in from the left; 4 top hatches pop open and all 4 Beatles pop out waving (`"ALL ABOARD!"`) while MASSIVE `"YELLOW SUBMARINE!"` (`72pt`) bounces above!
- 18s–40s (Blue Meanies Invasion!): 3 spiky-eared, sinister-cute **Blue Meanies** bounce in from the right (`x=880..1180`) firing gray `"NO MUSIC!"` storm clouds that briefly dim the right side of the screen!
- 40s–58s (Love & Music Blaster!): The Beatles pop giant cartoon megaphone horns out of the submarine and blast a stream of glowing red/pink hearts and MASSIVE `"ALL YOU NEED IS LOVE!"` word-bombs!
- 58s–72s (Technicolor Peace Party): The hearts hit the Blue Meanies—*POP!*—turning them neon pink and yellow! Meanies and Beatles dance together on top of the submarine as rainbow bubbles fill the sea!
""",
    },
    {
        "num": 7,
        "time_range": "7:12 - 8:24",
        "title": "CLIP 7: MAGICAL MYSTERY TOUR BUS (1967-1968)",
        "era_badge": "1967 • MYSTERY TOUR",
        "filename": "beatles_clip_07_mystery_bus.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (NEON RAINBOW HIGHWAY & ROLLING HILLS):
- Backdrop: Vivid twilight-violet sky (`(135, 45, 90)`) with glowing stars, rolling neon-green & lime cartoon hills scrolling left at `280 px/s`, and a **bouncy rainbow-striped Magical Mystery Tour Bus** (`w=520, h=240`) with spinning oversized tires!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–16s (Roll Up!): MASSIVE `"MAGICAL MYSTERY TOUR!"` (`68pt`) unfurls! The bus bounces in honking (`*HONK HONK!*` yellow starbursts) with all 4 Beatles hanging out the windows cheering!
- 16s–40s (3 Rapid Surreal Gag Cutaways):
  * 16s–24s: John pops onto the bus roof wearing giant cartoon walrus tusks (`"GOO GOO G'JOOB!"`).
  * 24s–32s: Paul dances on a glowing emerald hill (`"FOOL ON THE HILL"`) playing a flute surrounded by swirling neon birds!
  * 32s–40s: George floats alongside the bus on a purple magic carpet while Ringo juggles 4 glowing drumsticks!
- 40s–56s (Strawberry Fields & Penny Lane): Giant glowing red strawberries & golden streetlamps zip past as rainbow musical notes pour from the bus tailpipe!
- 56s–72s (Turbo Sky Jump!): The bus hits a neon ramp at `x=820` and rockets into the starry sky leaving a massive rainbow trail!
""",
    },
    {
        "num": 8,
        "time_range": "8:24 - 9:36",
        "title": "CLIP 8: THE WHITE ALBUM POP-ART CHAOS (1968)",
        "era_badge": "1968 • THE WHITE ALBUM",
        "filename": "beatles_clip_08_white_album.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (HIGH-CONTRAST WARHOL POP-ART SPLIT PANELS):
- Backdrop: Instead of plain boring white, start stark white for 6s as a meta-joke, then **SHATTER** into a bold **4-quadrant Pop-Art grid** (Electric Yellow, Hot Pink, Cyan, Mint Green) with crisp black comic borders!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–14s (The Stark White Gag): Pure white screen for 6s; John & Paul walk in confused (`"WHERE'S THE COLOR?!"`)—then Ringo hits a crash cymbal and *BOOM!* the screen bursts into 4 vibrant Pop-Art panels with MASSIVE `"THE WHITE ALBUM!"` (`76pt`)!
- 14s–44s (Genre-Hopping Madness — 3 Wild Mini-Scenes):
  * 14s–24s (`"BLACKBIRD"`): Cool midnight-blue spotlight on Paul playing acoustic guitar while an animated glowing blackbird sings golden notes!
  * 24s–34s (`"HELTER SKELTER"`): Giant neon-red spiral playground slide! John & George slide down shredding guitars with electric lightning bolts (`*SHRED!*`)!
  * 34s–44s (`"OB-LA-DI"`): Ringo bounces on a giant vinyl trampoline juggling green apples!
- 44s–72s (30-Track Vinyl Storm): Live counter ticks `"TRACK 1 -> 30!"` as 30 colorful vinyl records rain behind all 4 Beatles rocking out in high-contrast style!
""",
    },
    {
        "num": 9,
        "time_range": "9:36 - 10:48",
        "title": "CLIP 9: ABBEY ROAD CROSSWALK GROOVE (1969)",
        "era_badge": "AUG 1969 • ABBEY ROAD",
        "filename": "beatles_clip_09_abbey_road.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (GOLDEN-HOUR LONDON SUNSET + ZEBRA CROSSWALK):
- Backdrop: Warm golden-amber & coral sunset sky (`(75, 135, 255)` to `(130, 195, 255)`) with leafy green Abbey Road tree canopies on both sides, a smiling **radiant Cartoon Sun** beaming golden rays from `(1130, 150)`, a cute white **VW Beetle** (`LMW 28IF`) parked on the left, and bold **black-and-white zebra crosswalk stripes** across `y=585..645`!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–24s (The Iconic Crosswalk Walk): MASSIVE `"ABBEY ROAD • 1969"` (`78pt`) pops in! All 4 Beatles strut left-to-right across the zebra stripes in exaggerated bouncy strides: John (white suit), Ringo (black coat), Paul (**gray suit + BARE FEET!**), George (blue denim)!
- 24s–48s (Crosswalk Funk & Sunbeams): They stop center-crosswalk, pull out their instruments, and groove to `"COME TOGETHER"` & `"HERE COMES THE SUN"`! Golden sunbeams sweep across the street as George's guitar glows!
- 48s–72s (The Medley Finale): All 4 link arms above the zebra stripes and launch into a synchronized sunset leap surrounded by swirling golden musical notes!
""",
    },
    {
        "num": 10,
        "time_range": "10:48 - 12:00",
        "title": "CLIP 10: THE ROOFTOP CONCERT FINALE (1969)",
        "era_badge": "JAN 1969 • SAVILE ROW ROOF",
        "filename": "beatles_clip_10_rooftop_finale.mp4",
        "scene_details": r"""
BACKGROUND & ATMOSPHERE (ELECTRIC SKY-BLUE LONDON SKYLINE + BILLOWING CLOUDS):
- Backdrop: Crisp London sky-blue gradient (`(235, 185, 110)` to `(250, 225, 175)`) with drifting fluffy cartoon clouds, distant Big Ben & London rooftops silhouette, brick Savile Row chimneys (`x=115, 1165`), stacked Fender amps, and animated wind streaks (`~~~`)!

SECOND-BY-SECOND CHOREOGRAPHY (72 SECONDS):
- 0s–18s (Rooftop Plug-In): MASSIVE `"THE ROOFTOP CONCERT!"` (`72pt`) slams in! John (fur coat), Paul (dark suit + beard), George (green pants + Telecaster), and Ringo (bright red coat at Ludwig drums) plug in as wind blows their hair!
- 18s–40s (Street Crowd & Dancing Bobbies): Below the rooftop ledge, tiny pedestrians look up (`"WHAT'S THAT?!"`), and two silly cartoon London Bobbies in tall helmets march in shouting `"STOP THE NOISE!"`—then get hit by musical notes and start breakdancing!
- 40s–58s (12-Minute Legacy Recap!): Confetti of guitars, green Apple Corps apples, and gold stars rains down behind 4 giant glowing milestone badges (`"1961 LIVERPOOL"`, `"1964 BEATLEMANIA"`, `"1967 SGT. PEPPER"`, `"FOREVER LEGENDS!"`).
- 58s–72s (Grand Finale Mega-Jump!): All 4 Beatles + the 2 Bobbies do a massive synchronized victory jump as `"THANKS FOR WATCHING! • THE BEATLES"` (`68pt`) lights up the sky!
""",
    },
]


def clear_terminal_3x():
    """Clear visible screen AND terminal scrollback buffer 3 times cleanly."""
    for _ in range(3):
        os.system("cls" if os.name == "nt" else "clear")
        sys.stdout.write("\033[3J\033[H\033[2J")
        sys.stdout.flush()


def build_prompt(clip: dict) -> str:
    """Assemble a complete, self-contained, ultra-detailed agent prompt using f-strings."""
    return f"""================================================================================
AGENT ASSIGNMENT: {clip["title"]} ({clip["time_range"]})
OUTPUT FILENAME: {clip["filename"]}
REQUIRED ASSET MODULE: beatles_assets.py (must be in same folder or PYTHONPATH)
================================================================================

ROLE & MISSION:
You are an expert Python + OpenCV 2D cartoon animation engineer. Build a standalone, super-performant Python script that imports `beatles_assets.py` and renders **{clip["title"]}** ({CLIP_DURATION_SEC} seconds @ {CLIP_FPS} FPS = {CLIP_TOTAL_FRAMES} frames, {VIDEO_WIDTH}x{VIDEO_HEIGHT} HD) as part of a 10-clip, 12-minute Beatles animated YouTube video.

--------------------------------------------------------------------------------
1. {SHARED_VISUAL_STYLE.strip()}
--------------------------------------------------------------------------------
2. YOUR SPECIFIC ANIMATED BACKGROUND, PROPS & SECOND-BY-SECOND CHOREOGRAPHY:
- Top-Left Era Badge (always visible at x=175, y=42): `{clip["era_badge"]}`
{clip["scene_details"].strip()}
--------------------------------------------------------------------------------
3. {TECH_AND_PERF_SPEC.strip()}
================================================================================
DELIVERABLE CHECKLIST:
[ ] Imports `beatles_assets as ba` and uses `ba.create_beatle_head`, `ba.create_guitar_sprite`, `ba.create_drum_kit_sprite`, `ba.draw_beatle_character`, `ba.make_big_headline`, and `ba.blit_bgra`.
[ ] Rich, vibrant animated background (NO plain white paper background!).
[ ] Massive kinetic headlines (68pt–96pt) + camera beat-shake + nonstop character motion.
[ ] Exact duration: {CLIP_DURATION_SEC}s ({CLIP_TOTAL_FRAMES} frames @ {CLIP_FPS} FPS).
[ ] Compressed 720p MP4 with `-profile:v baseline -level 3.1 -pix_fmt yuv420p -movflags +faststart`.
[ ] Verified with `ffprobe` AND visual inspection of 3 extracted MP4 frames (NO black screen!).
"""


def main():
    parser = argparse.ArgumentParser(description="Beatles 10-Clip Pop-Art Prompt Generator (1-by-1 Interactive Mode)")
    parser.add_argument("--clip", type=int, choices=range(1, 11), help="Print only a specific clip (1-10)")
    parser.add_argument("--all", action="store_true", help="Print all 10 prompts continuously without pausing")
    parser.add_argument("--save", action="store_true", help="Save each prompt as a .txt file in ./beatles_prompts/")
    args = parser.parse_args()

    selected = [c for c in CLIPS if args.clip is None or c["num"] == args.clip]

    if args.save:
        out_dir = "beatles_prompts"
        os.makedirs(out_dir, exist_ok=True)
        for c in selected:
            path = os.path.join(out_dir, f"clip_{c['num']:02d}_prompt.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(build_prompt(c))
            print(f"Saved: {path}")
        return

    if args.all or args.clip is not None:
        clear_terminal_3x()
        for c in selected:
            print(build_prompt(c))
            print("\n")
        return

    # Default: Interactive 1-by-1 mode with 3x terminal clear before each prompt
    for idx, c in enumerate(selected, start=1):
        clear_terminal_3x()
        print(f">>> PROMPT {idx} OF {len(selected)} | COPY EVERYTHING BELOW THIS LINE <<<\n")
        print(build_prompt(c))
        if idx < len(selected):
            try:
                input(f"\n>>> Finished copying Clip {idx}? Press ENTER to clear terminal (3x) and show Clip {idx + 1}/10...")
            except (KeyboardInterrupt, EOFError):
                print("\nExited.")
                break
        else:
            print("\n>>> ALL 10 PROMPTS COMPLETE! <<<")


if __name__ == "__main__":
    main()
