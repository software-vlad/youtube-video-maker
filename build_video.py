#!/usr/bin/env python3
"""
================================================================================
MASTER DOCUMENTARY MANIFEST & DYNAMIC ASSET DRIVER (build_video.py)
Grateful Dead: Secret Lore, Acid Tests, Pranks & Crazy Untold Tales (1946 - 2026)
================================================================================
"""

import os
import json
import argparse

from builder_library import (
    DocumentaryRenderer,
    build_documentary_pipeline
)

DISK_IMAGES = []
SOURCE_VIDEOS_MAP = {}
VIDEO_CLIPS_CATALOG = {}


def init_assets(image_dir: str, videos_json_path: str):
    """Dynamically indexes images from disk and videos from the provided JSON."""
    global DISK_IMAGES, SOURCE_VIDEOS_MAP

    if os.path.isdir(image_dir):
        valid_exts = ('.jpg', '.jpeg', '.png', '.webp')
        DISK_IMAGES = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(valid_exts)])
        print(f"[INIT] Loaded {len(DISK_IMAGES)} images from '{image_dir}' (Index 0 to {len(DISK_IMAGES)-1})")
    else:
        print(f"[WARN] Image directory '{image_dir}' not found.")

    if os.path.exists(videos_json_path):
        with open(videos_json_path, "r", encoding="utf-8") as f:
            v_data = json.load(f)
        for i, item in enumerate(v_data):
            v_idx = item.get("idx", i)
            SOURCE_VIDEOS_MAP[v_idx] = item
        print(f"[INIT] Loaded {len(SOURCE_VIDEOS_MAP)} source videos from '{videos_json_path}'")
    else:
        print(f"[WARN] Videos JSON '{videos_json_path}' not found.")


def get_image_by_idx(idx: int) -> str:
    """Returns filename from the image directory by alphabetical index (0, 1, 2...)."""
    if not DISK_IMAGES:
        return idx
    if idx < 0 or idx >= len(DISK_IMAGES):
        raise IndexError(f"Image index {idx} out of bounds! Valid range: 0 to {len(DISK_IMAGES) - 1}")
    return DISK_IMAGES[idx]


img = get_image_by_idx


def cut_clip(video_idx: int, start: str, end: str, clip_id: str = None) -> str:
    """Cuts a slice from SOURCE_VIDEOS_MAP[video_idx] and registers it."""
    if clip_id is None:
        clip_id = f"clip_v{video_idx}_{start.replace(':', '')}_{end.replace(':', '')}"

    src = SOURCE_VIDEOS_MAP.get(video_idx)
    if src:
        title = src.get("title", f"Video {video_idx}")
        url = src.get("url", "")
    else:
        title = f"Clip {clip_id}"
        url = ""

    VIDEO_CLIPS_CATALOG[clip_id] = {
        "title": f"{title} [{start} - {end}]",
        "url": url,
        "start": start,
        "end": end
    }
    return clip_id


def build_story_manifest():
    """Builds the complete 10-act documentary focused on the wildest untold tales."""
    return [
        # ======================================================================
        # ACT 0: HIGH-ENERGY COLD OPEN SIZZLE MONTAGE & THE SECRET CIRCUS
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 3.8,
                "year": "1959 - 2026",
                "text": "CIA LABS - ACID CAKE - CRAZY UNTOLD TALES",
                "sub_text": "SAN FRANCISCO CALIFORNIA",
                "mode": "char",
                "images": [img(260)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(58, "00:00:25", "00:01:35", "intro_tw_anim_bg"),
                "narration": ""
            },
            {
                "type": "rapid_montage",
                "default_dur": 6.4,
                "images": [
                    img(193), img(163), img(189), img(237), img(15), img(218),
                    img(1), img(63), img(238), img(155), img(128), img(9),
                    img(213), img(90), img(201), img(210), img(127), img(255),
                    img(288), img(150), img(157), img(79), img(73), img(136)
                ],
                "transition": "flash",
                "backdrop_video_id": cut_clip(137, "00:04:00", "00:05:20", "intro_sizzle_ggp_bg"),
                "narration": ""
            },
            {
                "type": "quad_grid",
                "default_dur": 5.6,
                "grid_images": [img(193), img(238), img(210), img(255)],
                "transition": "zoom_punch",
                "header": "THE WILDEST UNTOLD CIRCUS IN ROCK",
                "sub_header": "MKUltra Guinea Pigs - Spiked TV Coffee - Desert Camels",
                "backdrop_video_id": cut_clip(196, "00:01:00", "00:02:15", "intro_quad_vh1_bg"),
                "caption": "CIA hospital labs - Playboy LSD prank - Veneta Naked Pole Guy - Giza desert sand",
                "caption_tag": "BEYOND THE HITS",
                "narration": "Forget the gentle tie-dye clichés. The real Grateful Dead lived inside CIA drug labs, spiked Hugh Hefner's coffee urn with liquid acid, shoved each other down staircases, and dragged speaker walls across the Sahara."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(45, "00:00:15", "00:01:55", "intro_conan_playboy_live"),
                "header": "1969 - PLAYBOY AFTER DARK PRANK",
                "sub_header": "Bill Kreutzmann Tells How Owsley Dosed the Crew",
                "transition": "push_left",
                "narration": "Drummer Bill Kreutzmann still laughs about nineteen sixty-nine, when their mad-scientist soundman poured pure LSD straight into the Playboy studio coffee pot."
            },
            {
                "type": "triptych",
                "default_dur": 5.4,
                "images": [img(115), img(150), img(79)],
                "transition": "slide_down",
                "header": "MUGSHOTS BRIEFCASES AND RIOT TEAR GAS",
                "sub_header": "Bourbon Street Cuffs - Heroin Briefcase - Deer Creek 1995",
                "backdrop_video_id": cut_clip(125, "00:00:30", "00:01:45", "intro_trip_chaos_bg"),
                "caption": "New Orleans jail - Jerrys secret briefcase - Deer Creek gatecrashing fence riot",
                "caption_tag": "SECRETS IN THE VAULT",
                "narration": "Behind the smiles sat embezzled fortunes, secret band firings, cursed keyboard seats, and a drummer bashing snare cadences right on top of his father's coffin."
            },
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1995 - 2026",
                "text": "THE SHOW OUTLIVED NEARLY EVERY FOUNDER",
                "sub_text": "CHICAGO TO SAN FRANCISCO",
                "mode": "char",
                "images": [img(254)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(146, "00:01:00", "00:02:15", "intro_tw_95_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(51, "00:12:15", "00:13:55", "intro_homecoming_live"),
                "header": "JANUARY 17 2026 - SAN FRANCISCO",
                "sub_header": "Tens of Thousands Gather to Say Goodbye to Bobby Weir",
                "transition": "dip_white",
                "narration": "Sixty years after their pizza-parlor debut, tens of thousands flooded San Francisco Civic Center in January twenty twenty-six to bid farewell to Bob Weir."
            },
            {
                "type": "quote_card",
                "default_dur": 5.0,
                "images": [img(151)],
                "quote": "Constantly choosing the lesser of two evils is still choosing evil",
                "speaker": "Jerry Garcia",
                "mode": "word",
                "transition": "crossfade",
                "backdrop_video_id": cut_clip(37, "00:00:10", "00:01:20", "intro_quote_bg"),
                "narration": "These are the wildest, strangest true stories nobody tells you about the Grateful Dead."
            }
        ],

        # ======================================================================
        # ACT 1: MKULTRA GUINEA PIGS, AXE ACCIDENTS & WATTS BROTHELS (1946 - 1966)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1946 - 1966",
                "text": "A CHOPPED FINGER AND A CIA HOSPITAL",
                "sub_text": "SANTA CRUZ TO PALO ALTO",
                "mode": "char",
                "images": [img(193)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(97, "00:00:15", "00:01:25", "act1_tw_mkultra_bg"),
                "narration": ""
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(152), img(163)],
                "right": [img(70), img(206)],
                "transition": "push_right",
                "header": "1946 - JERRY LOSES A FINGER TO AN AXE",
                "sub_header": "Childhood Chores Shape Guitar History at Age Four",
                "backdrop_video_id": cut_clip(182, "00:00:02", "00:01:08", "act1_axe_bg"),
                "caption": "Young Jerry and brother Tiff - chopped right middle finger - Dana Morgans Music Store",
                "caption_tag": "FOUR FINGERS",
                "narration": "At age four in nineteen forty-six, Jerry Garcia held firewood while his older brother Tiff swung an axe--cleanly slicing off two-thirds of Jerry's right middle finger, forcing him to invent a weird, crab-like picking style."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(189), img(94), img(226), img(50)],
                "transition": "zoom_punch",
                "header": "1965 - DICTIONARY NAME AND TEENAGE RUNAWAY",
                "sub_header": "Magoos Pizza - Funk and Wagnalls - Banjo in the Alley",
                "backdrop_video_id": cut_clip(243, "00:00:25", "00:01:45", "act1_warlocks_bg"),
                "caption": "Magoos Pizza debut - Grateful Dead dictionary page - Phil on trumpet - 16 year old Weir",
                "caption_tag": "HOW THEY MET",
                "narration": "Sixteen-year-old Bob Weir literally met Jerry on New Year's Eve by following the sound of a banjo down a Palo Alto alley. Two years later, needing a new band name, Jerry opened a dictionary at random and landed on the Grateful Dead."
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(193), img(181)],
                "right": [img(243), img(246)],
                "transition": "slide_up",
                "header": "CIA MKULTRA LAB RATS IN MENLO PARK",
                "sub_header": "Uncle Sam Pays Robert Hunter and Ken Kesey to Trip",
                "backdrop_video_id": cut_clip(261, "00:01:00", "00:02:20", "act1_mkultra_split_bg"),
                "caption": "Menlo Park VA Hospital - young Ken Kesey - Robert Hunter - whiskey-loving Pigpen",
                "caption_tag": "MKULTRA SECRET",
                "narration": "Before writing a single Dead lyric, poet Robert Hunter and author Ken Kesey actually volunteered at Menlo Park Veterans Hospital as paid CIA MKUltra guinea pigs--swallowing secret doses of LSD and mescaline for twenty bucks a day."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(97, "00:01:10", "00:02:45", "act1_mkultra_doc_live"),
                "header": "MKULTRA BACKFIRES - THE LYRICIST ESCAPES",
                "sub_header": "How Government Mind Control Spawned Psychedelic Rock",
                "transition": "whip_left",
                "narration": "The CIA wanted mind-control weapons. Instead, Hunter walked out of that government lab hallucinating music and went straight home to write Dark Star."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(37, "00:00:35", "00:02:10", "act1_acid_tests_blank_live"),
                "header": "1965 TO 1966 - JERRY ON THE ACID TESTS",
                "sub_header": "Garbage Cans of Electric Kool Aid and Pure Chaos",
                "transition": "crossfade",
                "narration": "At Kesey's Acid Tests, nobody even cared if the band stopped playing mid-song, because half the room was busy melting into the strobe lights."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(180), img(95), img(133), img(207)],
                "transition": "push_left",
                "header": "LA HONDA FURTHER AND HELLS ANGELS",
                "sub_header": "Redwood Cabins - Painted Bus - Sledgehammers and Bikers",
                "backdrop_video_id": cut_clip(94, "00:01:00", "00:02:20", "act1_pranksters_bg"),
                "caption": "Kesey La Honda cabin - Further bus - Sonny Barger Hells Angels - Mountain Girl",
                "caption_tag": "MERRY PRANKSTERS",
                "narration": "Out at Kesey's redwood cabin, Beat legend Neal Cassady flipped sledgehammers mid-air beside Hells Angels boss Sonny Barger, while Mountain Girl jumped aboard Further and later married Jerry."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(208), img(91), img(286), img(284)],
                "transition": "flash",
                "header": "1966 - WHO CARES GARBAGE CAN PUNCH",
                "sub_header": "Muir Beach - Fillmore - Watts Fire Breathing",
                "backdrop_video_id": cut_clip(160, "00:00:10", "00:01:40", "act1_acid_koolaid_bg"),
                "caption": "Muir Beach flyer - Fillmore strobes - Wavy Gravy guarding LSD punch - Watts Acid Test",
                "caption_tag": "ELECTRIC KOOL AID",
                "narration": "In Watts, clown Wavy Gravy guarded two giant garbage cans--one spiked with acid and one clean--until a weeping girl asked which was which and a prankster laughed, Who cares, before pouring both cans into her cup."
            },
            {
                "type": "split",
                "default_dur": 6.4,
                "left": [img(237), img(16)],
                "right": [img(218), img(142)],
                "transition": "slide_down",
                "header": "THE WATTS BROTHEL AND RAW STEAK DIET",
                "sub_header": "Pot Brownies for Cops and Owsleys No Vegetable Rule",
                "backdrop_video_id": cut_clip(290, "00:01:00", "00:02:20", "act1_watts_pink_bg"),
                "caption": "Watts pink house - Barbara offering cop pot brownies - Owsley steak fridge - sneaking burgers",
                "caption_tag": "PURE INSANITY",
                "narration": "In nineteen sixty-six they rented a pink house in Watts right next to a working brothel whose hookers called the cops because band rehearsals scared away johns. Inside, financier Owsley stuffed the fridge exclusively with raw slabs of steak--forcing Jerry and Bill to sneak out at night for candy bars and hamburgers."
            },
            {
                "type": "quad_grid",
                "default_dur": 5.8,
                "grid_images": [img(275), img(250), img(161), img(229)],
                "transition": "whip_right",
                "header": "TRIPS FESTIVAL TO THE PANHANDLE",
                "sub_header": "San Francisco Explodes Into Psychedelic Overload",
                "backdrop_video_id": cut_clip(172, "00:01:30", "00:02:50", "act1_trips_bg"),
                "caption": "Longshoremens Hall - San Jose Acid Test - Jerry Les Paul - Phil Starfire bass",
                "caption_tag": "BIRTH OF THE SCENE",
                "narration": "By early sixty-six, their Trips Festival jam had turned San Francisco inside out, launching them onto flatbed trucks in Golden Gate Park."
            }
        ],

        # ======================================================================
        # ACT 2: BEAR'S ACID EMPIRE, THE 710 RAID & STAIRCASE SHOVE (1967 - 1968)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1967 - 1968",
                "text": "350000 ACID HITS AND A STAIRCASE SHOVE",
                "sub_text": "710 ASHBURY TO THE MATRIX",
                "mode": "char",
                "images": [img(15)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(59, "00:02:00", "00:03:15", "act2_tw_bear_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(290, "00:00:30", "00:02:05", "act2_owsley_300k_live"),
                "header": "AUGUSTUS OWSLEY STANLEY III - THE ACID KING",
                "sub_header": "Grandson of a US Senator Cooks Millions of Pure Tabs",
                "transition": "push_left",
                "narration": "Their bankroller was Augustus Owsley Stanley the Third--grandson of a Kentucky senator, college dropout, and underground chemist who cooked millions of doses before the feds finally raided his Orinda lab."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(15), img(221), img(0), img(265)],
                "transition": "zoom_punch",
                "header": "WHITE LIGHTNING TO LOMPOC PRISON",
                "sub_header": "350000 Doses Seized - Prison Metalwork and Belt Buckles",
                "backdrop_video_id": cut_clip(120, "00:05:00", "00:06:20", "act2_bear_lab_bg"),
                "caption": "1967 arraignment mugshot - Orinda lab raid - 350000 LSD tablets - Lompoc prison craft",
                "caption_tag": "BEAR STANLEY",
                "narration": "Busted with three hundred fifty thousand tabs of White Lightning and Blue Cheer, Bear served federal prison time in Lompoc--where he passed the years casting bronze Steal Your Face belt buckles."
            },
            {
                "type": "quad_grid",
                "default_dur": 5.8,
                "grid_images": [img(1), img(2), img(134), img(122)],
                "transition": "slide_down",
                "header": "1967 - CHAOS INSIDE 710 ASHBURY",
                "sub_header": "Open Doors - Haight Tourists - Sleeping on Bare Floors",
                "backdrop_video_id": cut_clip(79, "00:00:25", "00:01:45", "act2_710_house_bg"),
                "caption": "710 Ashbury Victorian - Haight street gawkers - Herb Greene shoot - floor naps",
                "caption_tag": "HAIGHT ASHBURY",
                "narration": "At seven-ten Ashbury Street, tourists gawked right up the porch stairs while runaways, bikers, and groupies slept wall to wall across dirty hardwood floors."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(154, "00:00:05", "00:01:35", "act2_bust_presser_live"),
                "header": "OCTOBER 1967 - NARCOTICS RAID PRESSER",
                "sub_header": "Band Laughs Off Police Bust Straight From the Front Porch",
                "transition": "cut",
                "narration": "When San Francisco narcotics officers kicked down their door on October second, sixty-seven and cuffed Bobby, Pigpen, and Rock Scully, the band immediately held a grinning porch press conference mocking the drug laws."
            },
            {
                "type": "split",
                "default_dur": 5.8,
                "left": [img(46), img(117)],
                "right": [img(138), img(106)],
                "transition": "push_right",
                "header": "MUGSHOTS BE INS AND BIKER FUNERALS",
                "sub_header": "Flatbed Park Amps for Fallen Hells Angel Chocolate George",
                "backdrop_video_id": cut_clip(178, "00:00:15", "00:01:40", "act2_chocolate_bg"),
                "caption": "1967 mugshots - laughing presser - Golden Gate Park Be In - Chocolate George funeral",
                "caption_tag": "1967 REBELLION",
                "narration": "Months after dosing the Human Be-In, they hauled amps onto a park truck to roar through the funeral of fallen Hells Angel Chocolate George."
            },
            {
                "type": "quad_grid",
                "default_dur": 5.8,
                "grid_images": [img(205), img(144), img(10), img(103)],
                "transition": "whip_left",
                "header": "MONTEREY POP AND HIDDEN COVER ART",
                "sub_header": "Stolen Library Skeletons and Secret Eat Acid Typography",
                "backdrop_video_id": cut_clip(115, "00:01:00", "00:02:20", "act2_aoxomoxoa_bg"),
                "caption": "Monterey behind Hendrix - Jerry and Jimi - library Skull and Roses - Eat Acid cover",
                "caption_tag": "PSYCHEDELIC LORE",
                "narration": "They played Monterey Pop right before Jimi Hendrix set his guitar ablaze, swiped their Skull and Roses drawing out of a nineteenth-century library book, and snuck the hidden message Eat Acid right onto Aoxomoxoa."
            },
            {
                "type": "split",
                "default_dur": 5.8,
                "left": [img(215), img(203)],
                "right": [img(272), img(65)],
                "transition": "slide_up",
                "header": "1968 - SCIENTOLOGY KEYS AND CAMPUS RIOTS",
                "sub_header": "Olompali Pool - Mickey Hart - Columbia Flatbed Takeover",
                "backdrop_video_id": cut_clip(98, "00:01:00", "00:02:20", "act2_1968_campus_bg"),
                "caption": "Olompali ranch pool - young Mickey - Scientology pianist TC - Columbia 1968 strike",
                "caption_tag": "1968 UPHEAVAL",
                "narration": "At Novato's Olompali commune before the mansion burned down, second drummer Mickey Hart and Scientology-trained avant-garde pianist Tom Constanten joined--right before they snuck past New York cops to play a student uprising at Columbia."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(144, "00:01:05", "00:02:40", "act2_staircase_shove_live"),
                "header": "THE NIGHT JERRY THREW PHIL DOWN THE STAIRS",
                "sub_header": "Grieving Neal Cassady Triggers a Backstage Explosion",
                "transition": "flash",
                "narration": "Behind closed doors, things got violent. When Phil Lesh froze during a sixty-eight Carousel Ballroom gig grieving Neal Cassady, gentle Jerry snapped, screamed You play motherfucker, and hurled Phil down a flight of wooden stairs."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.4,
                "grid_images": [img(63), img(146), img(38), img(195)],
                "transition": "crossfade",
                "header": "AUGUST 1968 - FIRING BOBBY AND PIGPEN",
                "sub_header": "Owsley Secretly Tapes the Meeting - Mickey and the Hartbeats",
                "backdrop_video_id": cut_clip(144, "00:04:30", "00:05:55", "act2_hartbeats_bg"),
                "caption": "Carousel stairwell - angry Jerry - secret firing tape - Mickey and the Hartbeats club gig",
                "caption_tag": "SECRET COUP",
                "narration": "Worse came that August: frustrated by sloppy playing, Jerry and Phil secretly fired Bob Weir and Pigpen in a meeting Owsley actually recorded on tape--even booking jazz-acid gigs at The Matrix as Mickey and the Hartbeats until Bobby and Pigpen simply kept showing up to practice."
            },
            {
                "type": "triptych",
                "default_dur": 5.2,
                "images": [img(47), img(236), img(244)],
                "transition": "dip_white",
                "header": "WOODSHEDDING JAZZ CHORDS TO SURVIVE",
                "sub_header": "Bobby Studies McCoy Tyner While Debt Piles Up",
                "backdrop_video_id": cut_clip(53, "00:03:00", "00:04:20", "act2_tyner_bg"),
                "caption": "Bobby studying piano voicings - lonely Pigpen - Rock Scully juggling Warner debts",
                "caption_tag": "REINVENTION",
                "narration": "Terrified of losing his spot, Bobby locked himself away learning McCoy Tyner piano voicings on guitar--just as Warner Brothers slapped them with a hundred-eighty-thousand-dollar studio debt bill."
            }
        ],

        # ======================================================================
        # ACT 3: PLAYBOY COFFEE, 800-HIT CAKE & WOODSTOCK SHOCKS (1969 - 1970)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1969",
                "text": "DOSED COFFEE AND 800 HITS OF FROSTING",
                "sub_text": "HOLLYWOOD TO ALTAMONT",
                "mode": "char",
                "images": [img(238)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(45, "00:02:00", "00:03:20", "act3_tw_69_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(253, "00:03:00", "00:04:45", "act3_playboy_4k_live"),
                "header": "JANUARY 18 1969 - PLAYBOY AFTER DARK",
                "sub_header": "Glowing Green Poncho While Cameramen Melt Into the Floor",
                "transition": "push_right",
                "narration": "In January sixty-nine they taped Playboy After Dark. While Jerry sang Mountains of the Moon, Owsley quietly poured liquid LSD straight into the studio coffee urn--dosing the cameramen, lighting crew, and bewildered party guests."
            },
            {
                "type": "split",
                "default_dur": 5.8,
                "left": [img(239), img(238)],
                "right": [img(137), img(253)],
                "transition": "slide_up",
                "header": "HEFNERS PIPE AND SHEL SILVERSTEINS BAR",
                "sub_header": "Nobody Left Sober on the CBS Soundstage",
                "backdrop_video_id": cut_clip(253, "00:01:00", "00:02:15", "act3_hefner_bg"),
                "caption": "Jerry poncho - spiked CBS coffee urn - confused Hugh Hefner - buddy Shel Silverstein",
                "caption_tag": "PRANK OF THE CENTURY",
                "narration": "Hugh Hefner stood stiffly puffing his pipe while crew members stripped and wept--and Jerry swore it was the only time he ever played a television show where the entire production melted before the credits rolled."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(112, "00:00:05", "00:01:45", "act3_800hit_cake_live"),
                "header": "NOVEMBER 7 1969 - 800 HITS OF ACID FROSTING",
                "sub_header": "Jerry Tells How He Accidentally Ate a Mafia Hallucination",
                "transition": "flash",
                "narration": "Ten months later backstage at the Fillmore, Jerry spotted a birthday cake, licked a generous swipe of frosting off his finger, and was promptly told that cake contained eight hundred hits of LSD."
            },
            {
                "type": "split",
                "default_dur": 5.8,
                "left": [img(92), img(155)],
                "right": [img(128), img(43)],
                "transition": "whip_left",
                "header": "PLAYING FOR HIS LIFE TO ELECTRIC SHOCKS",
                "sub_header": "Fillmore Paranoia and Woodstock Blue Sparks",
                "backdrop_video_id": cut_clip(233, "00:00:30", "00:01:45", "act3_cake_sparks_bg"),
                "caption": "Fillmore 69 cake - LSD frosting panic - Woodstock blue sparks - Bobby knocked flat",
                "caption_tag": "SURVIVING 1969",
                "narration": "Convinced the entire audience was the Mafia coming to assassinate him, Jerry decided, Well, I'll play for my life. Meanwhile at rain-soaked Woodstock, grounded mics threw blue sparks that hurled Bob Weir backward mid-song."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(233, "00:04:00", "00:05:35", "act3_woodstock_35v_live"),
                "header": "AUGUST 16 1969 - 35 VOLTS AT WOODSTOCK",
                "sub_header": "Rain Shorts the Gear During a Disaster Midnight Set",
                "transition": "slide_down",
                "narration": "Every time their fingers touched metal strings and lips grazed wet microphones, thirty-five volts jolted through their chests--turning Woodstock into their self-described worst concert ever."
            },
            {
                "type": "quad_grid",
                "default_dur": 5.8,
                "grid_images": [img(290), img(285), img(9), img(192)],
                "transition": "zoom_punch",
                "header": "HOG FARM OATMEAL TO ALTAMONT BLOODSHED",
                "sub_header": "Woodstock Mud Gives Way to Pool Cue Terror",
                "backdrop_video_id": cut_clip(63, "00:02:00", "00:03:20", "act3_altamont_quad_bg"),
                "caption": "Woodstock mud - Wavy Gravy breakfast - Altamont Hells Angels - Marty Balin knocked out",
                "caption_tag": "DECEMBER 6 1969",
                "narration": "Four months later at Altamont Speedway, Hells Angels hired for security knocked Jefferson Airplane's Marty Balin unconscious and fatally stabbed a fan right beside the stage."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(117, "00:00:10", "00:01:45", "act3_jerry_altamont_live"),
                "header": "JERRY GARCIA ON FLEEING ALTAMONT",
                "sub_header": "Cancelled Set and Helicopter Escape From Outlaw Chaos",
                "transition": "crossfade",
                "narration": "Terrified by the bloodshed, the Grateful Dead cancelled their own set, packed their gear, and sprinted straight onto an escape helicopter."
            },
            {
                "type": "triptych",
                "default_dur": 5.2,
                "images": [img(112), img(248), img(282)],
                "transition": "dip_white",
                "header": "HELICOPTERS CUTLERS AND BANKRUPTCY LETTERS",
                "sub_header": "Fleeing the Sixties Into 180000 Dollars of Red Ink",
                "backdrop_video_id": cut_clip(23, "00:00:15", "00:01:45", "act3_heli_debt_bg"),
                "caption": "Altamont chopper - Stones tour boss Sam Cutler - Warner Brothers 180k debt letter",
                "caption_tag": "CLOSE CALLS",
                "narration": "Escaping beside Rolling Stones fixer Sam Cutler, the band entered nineteen seventy flat broke, deeply traumatized, and hunted by cops."
            }
        ],

        # ======================================================================
        # ACT 4: BOURBON STREET BUST, BOOZE TRAIN & ESP TELEPATHY (1970 - 1971)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1970 - 1971",
                "text": "BOURBON STREET CUFFS AND DREAM TELEPATHY",
                "sub_text": "NEW ORLEANS TO PORT CHESTER",
                "mode": "char",
                "images": [img(213)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(163, "00:00:20", "00:01:35", "act4_tw_nola_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(128, "00:00:02", "00:01:24", "act4_nola_jerry_live"),
                "header": "JANUARY 31 1970 - BOURBON STREET RAID",
                "sub_header": "Jerry Speaks Hours After Police Storm Their Hotel",
                "transition": "push_left",
                "narration": "Thirty days into nineteen seventy, New Orleans narcs kicked down their French Quarter hotel doors, arresting nineteen people--turning their nightmare straight into Truckin'."
            },
            {
                "type": "triptych",
                "default_dur": 5.4,
                "images": [img(213), img(115), img(59)],
                "transition": "whip_right",
                "header": "BUSTED DOWN ON BOURBON STREET",
                "sub_header": "Mugshots - Barbiturates - Front Page Headlines",
                "backdrop_video_id": cut_clip(49, "00:00:30", "00:01:50", "act4_nola_trip_bg"),
                "caption": "710 Iberville hotel - French Quarter mugshots - Times Picayune morning front page",
                "caption_tag": "TRUCKIN ORIGIN",
                "narration": "After bailing out in a town where every crooked cop knew their faces, they jumped on a chartered train across Canada that made New Orleans look tame."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(121, "00:00:05", "00:01:40", "act4_festival_express_live"),
                "header": "JUNE 1970 - FESTIVAL EXPRESS BOOZE TRAIN",
                "sub_header": "Jerry and Bobby Stagger Through Rolling Prairie Jams",
                "transition": "flash",
                "narration": "Aboard the Festival Express train alongside Janis Joplin and The Band, nobody slept for five days straight."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(90), img(140), img(60), img(184)],
                "transition": "slide_up",
                "header": "BUYING CALGARY DRY AND BAREFOOT TV",
                "sub_header": "Stopping the Train for Whiskey - KQED Studio 1970",
                "backdrop_video_id": cut_clip(251, "00:02:00", "00:03:20", "act4_train_quad_bg"),
                "caption": "Canadian train - Janis Jerry Rick Danko singing drunk - Calgary liquor buyout - KQED barefoot",
                "caption_tag": "FESTIVAL EXPRESS",
                "narration": "When the train bar ran bone dry in Saskatchewan, they halted the locomotive, cleared out a prairie liquor store of every bottle on its shelves, and rolled back home to tape K Q E D television completely barefoot."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(293), img(292), img(204), img(68)],
                "transition": "crossfade",
                "header": "HORSE FALLS - MILES DAVIS AND PEDAL STEEL",
                "sub_header": "Zachariah Western - Antonioni - Teach Your Children",
                "backdrop_video_id": cut_clip(203, "00:04:00", "00:05:20", "act4_zach_miles_bg"),
                "caption": "Jerry falling off movie horse - Zabriskie Point - Miles Davis Fillmore - CSNY session",
                "caption_tag": "WEIRD 1970 QUESTS",
                "narration": "That same wild year, Jerry fell off a horse filming the psychedelic western Zachariah, traded pedal steel lessons for vocal tips from CSNY, and watched Miles Davis blow minds opening for them at Fillmore West."
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(62), img(257)],
                "right": [img(84), img(18)],
                "transition": "push_right",
                "header": "1971 - SECRET DREAM TELEPATHY EXPERIMENT",
                "sub_header": "2000 Fans Beam Images Into a Brooklyn Sleep Lab",
                "backdrop_video_id": cut_clip(123, "00:02:00", "00:03:20", "act4_esp_bg"),
                "caption": "Capitol Theatre ESP slides - Stanley Krippner telepathy lab - Duane Allman - Beach Boys",
                "caption_tag": "MIND EXPERIMENTS",
                "narration": "In February seventy-one at Port Chester, parapsychologist Stanley Krippner flashed secret art slides onstage and asked two thousand tripping fans to beam the images telepathically into a sleeping test subject miles away in Brooklyn--just weeks before Duane Allman and the Beach Boys crashed their Fillmore East farewell."
            },
            {
                "type": "triptych",
                "default_dur": 5.2,
                "images": [img(291), img(11), img(111)],
                "transition": "dip_white",
                "header": "ACOUSTIC CLASSICS TO A FRENCH CASTLE POOL",
                "sub_header": "Workingmans Dead - American Beauty - Chateau dHerouville",
                "backdrop_video_id": cut_clip(84, "00:00:05", "00:01:45", "act4_chateau_bg"),
                "caption": "San Francisco alley - American Beauty guitars - skinny dipping in France June 1971",
                "caption_tag": "FRANCE 1971",
                "narration": "When a broke French festival stranded them outside Paris in June seventy-one, they shrugged, invited the whole village into a chateau courtyard, and pushed everyone straight into the swimming pool."
            }
        ],

        # ======================================================================
        # ACT 5: THE PREACHER THIEF, NAKED POLE GUY & BETTY BOARDS (1971 - 1973)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1971 - 1973",
                "text": "COFFIN DRUMS CLOWN MASKS AND NAKED POLE GUY",
                "sub_text": "SAN RAFAEL TO OREGON",
                "mode": "char",
                "images": [img(185)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(114, "00:04:00", "00:05:15", "act5_tw_lenny_bg"),
                "narration": ""
            },
            {
                "type": "quad_grid",
                "default_dur": 6.4,
                "grid_images": [img(185), img(263), img(186), img(198)],
                "transition": "zoom_punch",
                "header": "REVEREND LENNY HART ROBS THE BAND BLIND",
                "sub_header": "Mickey Harts Own Father Embezzles Over 100000 Dollars",
                "backdrop_video_id": cut_clip(75, "00:06:00", "00:07:20", "act5_lenny_quad_bg"),
                "caption": "Manager Lenny Hart - fake Sunshine Co bank account - San Diego fake baptism arrest - Mickey quits",
                "caption_tag": "ULTIMATE BETRAYAL",
                "narration": "Sweeter still was the betrayal of manager Lenny Hart--Mickey Hart's own Pentecostal-preacher father--who funnelled over a hundred thousand dollars into a phony Sunshine Co account and fled to San Diego to run fake baptisms until cops collared him."
            },
            {
                "type": "split",
                "default_dur": 6.4,
                "left": [img(199), img(201)],
                "right": [img(121), img(130)],
                "transition": "slide_down",
                "header": "DRUMMING ON HIS FATHERS COFFIN AND SKULL FUCK",
                "sub_header": "The Downfall of Paris - Censored Title - Hes Gone",
                "backdrop_video_id": cut_clip(75, "00:08:00", "00:09:20", "act5_coffin_bg"),
                "caption": "Novato exile barn - Mickey drumming on Lenny coffin - rejected Skull Fuck LP - Hes Gone",
                "caption_tag": "REVENGE IN 4-4 TIME",
                "narration": "Mortified, Mickey quit for nearly four years--and when Lenny died in seventy-five, Mickey cleared the funeral parlor and furiously drummed The Downfall of Paris right on top of his father's casket. Meanwhile Warner rejected their album title Skull Fuck, forcing the band to sneak Dead Freaks Unite inside."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(182), img(176), img(110), img(54)],
                "transition": "push_left",
                "header": "1972 - ELVIS BACKUP SINGER AND BOZO MASKS",
                "sub_header": "Donna Jean Joins - Bozo and Bolo Buses - Creepy Masks",
                "backdrop_video_id": cut_clip(72, "00:01:00", "00:02:20", "act5_europe_bozo_bg"),
                "caption": "Donna confronting Jerry at Keystone - Keith piano - Europe 72 buses - Bozo clown masks",
                "caption_tag": "EUROPE 72",
                "narration": "Former Elvis session singer Donna Jean marched up to Jerry at Keystone Korner to get her pianist husband Keith hired, just before Europe seventy-two saw crew and band terrorizing airport customs wearing creepy rubber Bozo clown masks."
            },
            {
                "type": "split",
                "default_dur": 5.8,
                "left": [img(20), img(270)],
                "right": [img(26), img(235)],
                "transition": "whip_left",
                "header": "GERMAN GREEN SCREENS TO PIGPENS LAST BOW",
                "sub_header": "Beat Club 1972 - Tivoli - Bickershaw Mud - Failing Liver",
                "backdrop_video_id": cut_clip(69, "00:02:00", "00:03:20", "act5_beatclub_bg"),
                "caption": "Beat Club Bremen TV - Copenhagen stage - Bickershaw mud pit - gaunt Pigpen",
                "caption_tag": "END OF PIGPEN",
                "narration": "While German television soaked them in neon green-screens and English rain drowned Bickershaw, whiskey-battered Pigpen grew too frail to stand--playing his final concert that June."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(22, "00:01:30", "00:03:10", "act5_veneta_birdsong_live"),
                "header": "AUGUST 27 1972 - VENETA OREGON",
                "sub_header": "Sweltering 100 Degree Heat and Naked Pole Guy",
                "transition": "flash",
                "narration": "At Ken Kesey's hundred-degree Springfield Creamery benefit in Veneta, Oregon, the beer ran dry--and tripping fans shed every stitch of clothing on film."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(276), img(256), img(210), img(264)],
                "transition": "push_right",
                "header": "SUNSHINE DAYDREAM - NAKED POLE GUY",
                "sub_header": "LSD Yogurt Truck and Bare Ass Dancing Behind Jerry",
                "backdrop_video_id": cut_clip(61, "00:04:00", "00:05:20", "act5_poleguy_bg"),
                "caption": "Oregon heatwave - Keseys yogurt tubs - Naked Pole Guy behind Garcia - 16mm film crew",
                "caption_tag": "VENETA LEGEND",
                "narration": "Right behind Jerry's Alligator Stratocaster during Dark Star, one completely naked hippie climbed a wooden timber post and danced bare-ass for hours in broad daylight, immortalized forever in Sunshine Daydream."
            },
            {
                "type": "split",
                "default_dur": 6.4,
                "left": [img(24), img(23)],
                "right": [img(25), img(22)],
                "transition": "crossfade",
                "header": "THE LOST BETTY BOARDS IN A FLOODED LOCKER",
                "sub_header": "Priceless Soundboards Auctioned in 1986 Storage Wars",
                "backdrop_video_id": cut_clip(76, "00:00:30", "00:01:50", "act5_betty_boards_bg"),
                "caption": "Betty Cantor-Jackson mixing - Marin storage locker - 2017 tape return - 2025 foundation",
                "caption_tag": "BETTY BOARDS",
                "narration": "Sound engineer Betty Cantor-Jackson captured their crispest concerts on custom Nagra reels--until she fell behind on storage rent in eighty-six, sending a thousand priceless Betty Boards straight into a stranger's auctioned locker before Deadheads rescued them decades later."
            },
            {
                "type": "triptych",
                "default_dur": 5.4,
                "images": [img(135), img(245), img(283)],
                "transition": "slide_up",
                "header": "PIGPEN AT 27 TO 600000 AT WATKINS GLEN",
                "sub_header": "Founding Bluesman Passes as Crowds Triple Woodstock",
                "backdrop_video_id": cut_clip(114, "00:22:00", "00:23:20", "act5_watkins_bg"),
                "caption": "Hollywood Bowl finale - Pigpens Alta Mesa grave - 600000 fans at Watkins Glen 1973",
                "caption_tag": "1973 MILESTONES",
                "narration": "Pigpen died at twenty-seven in March seventy-three; four months later, six hundred thousand people swarmed Watkins Glen Raceway in one massive ocean of dust."
            }
        ],

        # ======================================================================
        # ACT 6: WALL OF SOUND, CORNELL CIA HOAX & PYRAMID ECLIPSE (1974 - 1979)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1974 - 1978",
                "text": "75 TONS OF SPEAKERS AND A PYRAMID ECLIPSE",
                "sub_text": "COW PALACE TO CAIRO",
                "mode": "char",
                "images": [img(127)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(242, "00:00:30", "00:01:45", "act6_tw_wos_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(44, "00:02:00", "00:03:40", "act6_wos_winterland_live"),
                "header": "OCTOBER 1974 - THE WALL OF SOUND LIVE",
                "sub_header": "Three Story Speaker Monolith at Winterland Ballroom",
                "transition": "zoom_punch",
                "narration": "In seventy-four they unveiled Owsley's seventy-five-ton Wall of Sound--a twenty-six-thousand-watt tower requiring dual phase-canceling microphones taped together so vocals wouldn't screech."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(127), img(279), img(108), img(280)],
                "transition": "slide_up",
                "header": "26400 WATTS AND LEAPFROGGING RIGS",
                "sub_header": "McIntosh Amps - Taped Dual Mics - Four Semi Trucks",
                "backdrop_video_id": cut_clip(93, "00:12:00", "00:13:20", "act6_wos_quad_bg"),
                "caption": "40 foot Cow Palace rig - McIntosh amp stacks - twin phase mics - 75 ton scaffolding",
                "caption_tag": "ENGINEERING MADNESS",
                "narration": "Hauling two leapfrogging scaffolding setups in semi-trucks while running their own indie label nearly bankrupted them inside twelve months."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(156, "00:02:00", "00:03:40", "act6_mob_records_live"),
                "header": "HOW THE MOB COUNTERFEITED DEAD RECORDS",
                "sub_header": "Independently Distributed Albums Bootlegged Overnight",
                "transition": "whip_right",
                "narration": "Making matters worse, East Coast mobsters allegedly flooded stores with counterfeit Wake of the Flood pressings, starving the band's San Rafael warehouse of cash."
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(224), img(212)],
                "right": [img(247), img(119)],
                "transition": "push_left",
                "header": "SEASTONES SUB BASS TO MOVIE BANKRUPTCY",
                "sub_header": "Melting Eardrums and Two Years Locked in an Edit Room",
                "backdrop_video_id": cut_clip(234, "00:02:00", "00:03:20", "act6_seastones_bg"),
                "caption": "Bear inspecting rig - Ned Lagin Seastones synths - Ron Rakow - Wake of the Flood boxes",
                "caption_tag": "1974 HIATUS",
                "narration": "After Ned Lagin's Seastones synthesizers shook floorboards loose during intermission, the exhausted Dead parked the Wall of Sound--while Jerry locked himself inside an editing room for two years cutting The Grateful Dead Movie and secretly getting hooked on smoking Persian heroin."
            },
            {
                "type": "quad_grid",
                "default_dur": 5.8,
                "grid_images": [img(158), img(268), img(114), img(37)],
                "transition": "crossfade",
                "header": "PERSIAN HEROIN AND ACE LIVING ROOM TAPES",
                "sub_header": "Movie Box Office Flop - Blues for Allah in Bobbys House",
                "backdrop_video_id": cut_clip(58, "00:03:00", "00:04:20", "act6_movie_flop_bg"),
                "caption": "Editing room marathon - Gary Gutierrez skeleton - box office flop - Bobbys home studio",
                "caption_tag": "HIATUS SECRETS",
                "narration": "Their animated movie bombed in theaters, forcing them to record Blues for Allah inside Bob Weir's living room in Mill Valley."
            },
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "MAY 8 1977",
                "text": "THE CIA HOAX AT CORNELL UNIVERSITY",
                "sub_text": "ITHACA NEW YORK",
                "mode": "char",
                "images": [img(105)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(43, "00:01:00", "00:02:15", "act6_tw_cornell_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(195, "00:03:00", "00:04:40", "act6_cornell_scarlet_live"),
                "header": "MAY 8 1977 - BARTON HALL CORNELL",
                "sub_header": "A May Snowstorm and an Unbelievably Clean Betty Board",
                "transition": "slide_down",
                "narration": "May eighth, seventy-seven at Cornell hit during a freak spring snowstorm--and came out sounding so impossibly immaculate that Deadheads spawned a cult conspiracy theory claiming the CIA faked the entire concert to test implanted memories."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(17), img(67), img(66), img(105)],
                "transition": "push_right",
                "header": "PEANUT BUTTER SANDWICHES AND MKULTRA MEMES",
                "sub_header": "Take a Step Back - 100000 Fans at Englishtown",
                "backdrop_video_id": cut_clip(43, "00:03:00", "00:04:20", "act6_cornell_quad_bg"),
                "caption": "Barton Hall - May 1977 snowstorm - ticket lore - viral Cornell CIA MKUltra hoax",
                "caption_tag": "CORNELL 77",
                "narration": "Fans swapped fake tickets for peanut butter sandwiches and heard Bob Weir beg squished front rows to Take a Step Back--before eighty-seven thousand packed Englishtown."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(138, "00:00:03", "00:01:50", "act6_egypt_abc_live"),
                "header": "SEPTEMBER 1978 - GREAT PYRAMID OF GIZA",
                "sub_header": "ABC News Captures Camels Carrying Gear Through Sahara",
                "transition": "flash",
                "narration": "Next came seventy-eight's wildest folly: blowing half a million dollars hauling gear across Egypt, where camels literally towed stuck trucks out of desert sand."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(255), img(61), img(183), img(40)],
                "transition": "whip_left",
                "header": "KINGS CHAMBER ECHOES AND PLASTER CASTS",
                "sub_header": "Wires Inside the Tomb - Kreutzmanns Broken Wrist",
                "backdrop_video_id": cut_clip(91, "00:02:00", "00:03:20", "act6_egypt_quad_bg"),
                "caption": "Sand-stuck trucks - camel tow - Kings Chamber tomb mics - Billy drumming in a cast",
                "caption_tag": "EGYPT MADNESS",
                "narration": "Crew ran microphone cables straight inside the Great Pyramid's King's Chamber to bounce echoes off pharaoh stone, while Bill Kreutzmann fractured his arm riding an Arabian horse and hammered all three concerts in a plaster cast."
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(129), img(273)],
                "right": [img(179), img(14)],
                "transition": "slide_up",
                "header": "THE ECLIPSE THAT CONVINCED PHIL LESH",
                "sub_header": "Total Lunar Eclipse Over the Sphinx on September 16 1978",
                "backdrop_video_id": cut_clip(102, "00:01:00", "00:02:20", "act6_eclipse_bg"),
                "caption": "Oud master Hamza El Din - Sept 16 lunar eclipse - Kesey on camels - Jihan Sadat",
                "caption_tag": "RETURN OF THE GODS",
                "narration": "Right as Sudanese master Hamza El Din joined them on September sixteenth, a total lunar eclipse turned the moon blood-red above the Sphinx--leaving Phil Lesh privately convinced their music had briefly woken ancient Egyptian gods."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(201, "00:00:02", "00:01:28", "act6_flying_joint_live"),
                "header": "NEW YEARS EVE - BILL GRAHAMS FLYING JOINT",
                "sub_header": "Soaring Over Winterland Atop a Blazing Paper Doobie",
                "transition": "dip_white",
                "narration": "Back in San Francisco on New Year's Eve, promoter Bill Graham descended from Winterland's rafters astride a glowing ten-foot joint--just before Blues Brothers Dan Aykroyd and John Belushi opened the night and the crew served hot breakfast at sunrise."
            },
            {
                "type": "triptych",
                "default_dur": 5.2,
                "images": [img(36), img(288), img(109)],
                "transition": "crossfade",
                "header": "BLUES BROTHERS TO DAWN EGGS AT WINTERLAND",
                "sub_header": "Closing a Cathedral Before Keith and Donna Exit",
                "backdrop_video_id": cut_clip(27, "00:05:00", "00:06:25", "act6_winterland_dawn_bg"),
                "caption": "Belushi and Aykroyd - flying joint stunt - fans eating sunrise eggs Jan 1 1979",
                "caption_tag": "FAREWELL WINTERLAND",
                "narration": "Weeks after Winterland's dawn breakfast, an exhausted, nodding-off Keith Godchaux and Donna Jean exited for good."
            }
        ],

        # ======================================================================
        # ACT 7: SHORT SHORTS, THE BRIEFCASE & 1986 COMA (1979 - 1989)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1979 - 1989",
                "text": "THE BLACK BRIEFCASE AND FIVE DAY COMA",
                "sub_text": "RADIO CITY TO MARIN GENERAL",
                "mode": "char",
                "images": [img(150)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(244, "00:00:20", "00:01:35", "act7_tw_coma_bg"),
                "narration": ""
            },
            {
                "type": "split",
                "default_dur": 5.8,
                "left": [img(175), img(174)],
                "right": [img(177), img(57)],
                "transition": "push_left",
                "header": "1979 TO 1980 - THE KEYS SEAT TURNS CURSED",
                "sub_header": "Keiths Fatal Marin Crash as Brent Mydland Storms In",
                "backdrop_video_id": cut_clip(166, "00:02:00", "00:03:20", "act7_keith_curse_bg"),
                "caption": "Asleep at piano - Feb 79 exit - Keiths fatal July 1980 crash - Brent Mydland joins",
                "caption_tag": "KEYBOARDIST CURSE",
                "narration": "Eighteen months after quitting, Keith Godchaux died in a Marin car crash at thirty-two--beginning the eerie Grateful Dead keyboardist curse just as bearded Hammond powerhouse Brent Mydland stepped in."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(124, "00:00:30", "00:02:10", "act7_franken_davis_live"),
                "header": "HALLOWEEN 1980 - FRANKEN AND DAVIS",
                "sub_header": "SNL Comedy Icons Roast the Band Backstage at Radio City",
                "transition": "slide_up",
                "narration": "In nineteen eighty, Saturday Night Live writers Al Franken and Tom Davis hijacked the Dead's Radio City Halloween broadcast with bizarre backstage comedy skits."
            },
            {
                "type": "quad_grid",
                "default_dur": 5.8,
                "grid_images": [img(3), img(240), img(281), img(52)],
                "transition": "whip_right",
                "header": "NEON PINK POLOS AND DAISY DUKE SHORTS",
                "sub_header": "Radio City Comedy - Warfield Acoustic - Bobbys Legs",
                "backdrop_video_id": cut_clip(42, "00:01:00", "00:02:20", "act7_shorts_quad_bg"),
                "caption": "Franken and Davis - Radio City stage - Warfield 1980 - Bob Weir neon short shorts",
                "caption_tag": "WILD EIGHTIES",
                "narration": "While acoustic shows revived their roots, Bobby Weir horrified conservative parents coast to coast by prancing in neon pink polos and ultra-short daisy dukes."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(21, "00:02:00", "00:03:35", "act7_letterman_82_live"),
                "header": "1982 - LATE NIGHT WITH DAVID LETTERMAN",
                "sub_header": "Jerry and Bobby Crack Up America on National TV",
                "transition": "zoom_punch",
                "narration": "On David Letterman, they looked like mischievous uncles, joking around even as Jerry's offstage life spiraled quietly out of control."
            },
            {
                "type": "split",
                "default_dur": 6.4,
                "left": [img(28), img(262)],
                "right": [img(150), img(156)],
                "transition": "flash",
                "header": "BIG STEVES GUNS AND THE BLACK BRIEFCASE",
                "sub_header": "23 Bindles Seized Inside an Unregistered BMW in 1985",
                "backdrop_video_id": cut_clip(183, "00:02:00", "00:03:20", "act7_briefcase_bg"),
                "caption": "Bodyguard Big Steve Parish - crew chief Ram Rod - secret briefcase - 1985 park arrest",
                "caption_tag": "THE DARK YEARS",
                "narration": "Guarded by gun-toting road boss Big Steve Parish, Jerry never went anywhere without a padlocked black leather briefcase--until January eighty-five, when park police busted him smoking freebase cocaine off tin foil inside an unregistered BMW."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(244, "00:00:45", "00:02:25", "act7_coma_doc_live"),
                "header": "JULY 1986 - FIVE DAY DIABETIC COMA",
                "sub_header": "Jerry Wakes Up Unable to Remember How to Play Guitar",
                "transition": "dip_black",
                "narration": "By July eighty-six, Jerry collapsed into a five-day diabetic coma. Waking up brain-fogged, he literally forgot how to hold a guitar and had to relearn chords from Merl Saunders."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(157), img(194), img(191), img(167)],
                "transition": "crossfade",
                "header": "LIGHTS OFF SESSIONS TO ZOMBIE PUPPETS",
                "sub_header": "Recording In the Dark in Pitch Black - Touch of Grey MTV",
                "backdrop_video_id": cut_clip(5, "00:00:30", "00:01:50", "act7_inthedark_bg"),
                "caption": "1986 coma news - Merl Saunders tutoring - pitch dark auditorium LP - skeleton video",
                "caption_tag": "1987 MIRACLE",
                "narration": "To recapture live magic in eighty-seven, they recorded In the Dark inside an empty Marin auditorium with every stage light shut off--before skeleton puppets launched Touch of Grey onto MTV."
            },
            {
                "type": "split",
                "default_dur": 6.0,
                "left": [img(77), img(21)],
                "right": [img(164), img(166)],
                "transition": "push_right",
                "header": "TOUCHHEADS ICE CREAM AND KONA SCUBA",
                "sub_header": "Ben and Jerry Never Asked Before Launching Cherry Garcia",
                "backdrop_video_id": cut_clip(85, "00:01:00", "00:02:20", "act7_cherry_scuba_bg"),
                "caption": "1987 lot overflow - Cherry Garcia pint - Hawaiian scuba dives - Jerry Garcia ties",
                "caption_tag": "POP EXPLOSION",
                "narration": "Suddenly Touchheads swarmed parking lots, Ben and Jerry's named Cherry Garcia ice cream after him without even asking first, and Jerry hid underwater scuba diving in Hawaii."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(87, "00:00:10", "00:01:45", "act7_bohemian_grove_live"),
                "header": "BOB WEIR ON BOHEMIAN GROVE SECRETS",
                "sub_header": "Inside Americas Most Secretive Elite Woodland Club",
                "transition": "slide_down",
                "narration": "Even weirder, Bob Weir casually admitted sneaking inside California's ultra-secretive Bohemian Grove retreat--rubbing shoulders with presidents and billionaires in the redwoods."
            }
        ],

        # ======================================================================
        # ACT 8: PIZZA TAPES THEFT, RIOTS & VAULT WARS (1990 - 2017)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "1990 - 2017",
                "text": "STOLEN CASSETTES RIOTS AND VAULT WARS",
                "sub_text": "NASSAU TO SOLDIER FIELD",
                "mode": "char",
                "images": [img(79)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(80, "00:02:00", "00:03:15", "act8_tw_90s_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(80, "00:04:00", "00:05:40", "act8_branford_eyes_live"),
                "header": "MARCH 29 1990 - BRANFORD MARSALIS AT NASSAU",
                "sub_header": "Jazz Titan Walks In Cold and Rewires Eyes of the World",
                "transition": "push_left",
                "narration": "In March ninety, jazz virtuoso Branford Marsalis walked backstage cold, picked up his soprano sax, and blew the doors off Nassau Coliseum."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(188), img(58), img(217), img(143)],
                "transition": "zoom_punch",
                "header": "ORNETTE COLEMAN AND THE STOLEN PIZZA TAPES",
                "sub_header": "Delivery Driver Swipes Jerrys Acoustic Master Cassette",
                "backdrop_video_id": cut_clip(40, "00:01:00", "00:02:20", "act8_pizza_tapes_bg"),
                "caption": "Branford MSG - Bruce Hornsby piano - Ornette Coleman 1993 - stolen Pizza Tapes reel",
                "caption_tag": "BACKSTAGE LORE",
                "narration": "Along with Ornette Coleman jamming Oakland in ninety-three, Jerry recorded intimate acoustic tapes with David Grisman and Tony Rice--only to have a pizza delivery guy swipe the master cassette straight off Jerry's kitchen table and leak bootlegs worldwide."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(56), img(278), img(277), img(214)],
                "transition": "whip_left",
                "header": "BRENTS OVERDOSE TO VINCE WELNICKS TRAGEDY",
                "sub_header": "The Keyboard Curse Claims Two More Souls - Nitrous Mafia",
                "backdrop_video_id": cut_clip(166, "00:05:00", "00:06:20", "act8_curse_quad_bg"),
                "caption": "Brent Mydland July 1990 - Vince joins 90 - Vinces 2006 tragedy - Nitrous Mafia tanks",
                "caption_tag": "LOT DARKNESS",
                "narration": "Brent Mydland died of a fatal speedball overdose in July ninety; replacement Vince Welnick lasted until ninety-five before tragic isolation led to his two thousand six suicide, all while ruthless Nitrous Mafia gangs flooded dark parking lots."
            },
            {
                "type": "split",
                "default_dur": 6.0,
                "left": [img(173), img(171)],
                "right": [img(4), img(12)],
                "transition": "slide_up",
                "header": "DICK CHENEY ANN COULTER AND THE WHITE HOUSE",
                "sub_header": "Cowboy Lyricist John Perry Barlows Strange Political Orbit",
                "backdrop_video_id": cut_clip(85, "00:05:00", "00:06:20", "act8_politics_bg"),
                "caption": "EFF founder Barlow - Barlow with Dick Cheney - Gore White House - Ann Coulter Deadhead",
                "caption_tag": "STRANGE FANS",
                "narration": "Wyoming cattleman and lyricist John Perry Barlow stayed pals with Dick Cheney while co-founding the Electronic Frontier Foundation--as Al Gore, Tucker Carlson, and Ann Coulter all confessed sneaking into Dead shows."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(125, "00:04:00", "00:05:40", "act8_deercreek_doc_live"),
                "header": "JULY 2 1995 - DEER CREEK GATE CRASH RIOT",
                "sub_header": "Mobs Tear Down Fences Under Police Tear Gas and Death Threats",
                "transition": "flash",
                "narration": "Everything shattered at Indiana's Deer Creek in July ninety-five: ticketless mobs ripped down fences, cops fired tear gas, and an anonymous killer mailed a note threatening to shoot Jerry onstage."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(79), img(78), img(254), img(251)],
                "transition": "dip_black",
                "header": "SOLDIER FIELD TO SERENITY KNOLLS REHAB",
                "sub_header": "July 9 Final Encore - August 9 1995 Final Sleep",
                "backdrop_video_id": cut_clip(12, "00:05:45", "00:07:15", "act8_soldier_field_bg"),
                "caption": "Deer Creek wall collapse - death threat - July 9 1995 Chicago finale - Serenity Knolls",
                "caption_tag": "AUGUST 9 1995",
                "narration": "Playing with the house lights flipped on out of sheer paranoia, Jerry staggered through one last Soldier Field show on July ninth--and died in his sleep at Serenity Knolls rehab exactly one month later."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(161, "00:05:00", "00:06:40", "act8_ganges_ashes_live"),
                "header": "APRIL 1996 - ASHES ON THE GANGES RIVER",
                "sub_header": "Split Between the Golden Gate and Indias Sacred Waters",
                "transition": "crossfade",
                "narration": "After twenty-five thousand mourners wept in Golden Gate Park, Bob Weir dumped half of Jerry's ashes off a boat under the Golden Gate Bridge--and scattered the rest into India's sacred Ganges River."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(96), img(51), img(148), img(120)],
                "transition": "push_right",
                "header": "VIGILS ASHES AND CARDBOARD CUTOUTS",
                "sub_header": "The Night Jerry Skipped the Rock Hall of Fame",
                "backdrop_video_id": cut_clip(139, "00:01:00", "00:02:20", "act8_vigil_cutout_bg"),
                "caption": "Golden Gate vigil - Bobby scattering ashes - Ganges River 1996 - 1994 cardboard Jerry",
                "caption_tag": "FATEFUL GOODBYES",
                "narration": "Only months before his death, Jerry had hated fame so badly he refused to attend their Rock Hall induction--forcing Bob to haul a cardboard cutout Jerry onto the podium."
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(123), img(124)],
                "right": [img(81), img(71)],
                "transition": "slide_down",
                "header": "VAULT WARS - COLLATERALIZING THE ARCHIVES",
                "sub_header": "Corporate Battle Over Putting Master Tapes Up for Loans",
                "backdrop_video_id": cut_clip(180, "00:01:00", "00:02:20", "act8_vault_wars_bg"),
                "caption": "Marin Tape Vault - 1990s venture capital clash - archivist Dick Latvala - David Lemieux",
                "caption_tag": "THE VAULT FIGHT",
                "narration": "Post-Jerry finances got ugly fast: surviving members brawled over whether to pledge the sacred Tape Vault as venture-capital collateral, while obsessed archivists Dick Latvala and David Lemieux rescued decades of reels."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(227), img(168), img(289), img(6)],
                "transition": "whip_right",
                "header": "MIRACLE LIVERS AND MILLION DOLLAR GUITARS",
                "sub_header": "Phil Gets Codys Liver - Wolf and Tiger Shatter Auctions",
                "backdrop_video_id": cut_clip(173, "00:02:00", "00:03:20", "act8_guitars_bg"),
                "caption": "Phils 1998 transplant scar - Jim Irsay Tiger 957k - Wolf nearly 2M auction - Alligator",
                "caption_tag": "PRICELESS RELICS",
                "narration": "Saved by a nineteen ninety-eight liver transplant from young donor Cody, Phil Lesh preached organ donation nightly--while Jerry's Tiger, Wolf, and Alligator guitars fetched millions at auction."
            },
            {
                "type": "split",
                "default_dur": 6.0,
                "left": [img(32), img(34)],
                "right": [img(44), img(89)],
                "transition": "dip_white",
                "header": "BILL WALTON TO FARE THEE WELL 2015",
                "sub_header": "NBA Hall of Famer Plays Percussion Backstage at 850 Shows",
                "backdrop_video_id": cut_clip(89, "00:01:00", "00:02:20", "act8_walton_ftw_bg"),
                "caption": "7 foot Bill Walton on tambourine - behind drum kit - Weir at Harvard - Chicago 2015",
                "caption_tag": "KEEPING IT WEIRD",
                "narration": "Seven-foot NBA legend Bill Walton attended over eight hundred fifty shows, Bob Weir lectured at Harvard Business School, and Trey Anastasio joined Chicago's fiftieth anniversary Fare Thee Well."
            },
            {
                "type": "triptych",
                "default_dur": 5.4,
                "images": [img(222), img(220), img(258)],
                "transition": "crossfade",
                "header": "OWSLEYS ASHES ON THE SOUNDBOARD",
                "sub_header": "2011 Outback Crash to 2015 Soldier Field Mixing Desk",
                "backdrop_video_id": cut_clip(59, "00:15:00", "00:16:20", "act8_bear_ashes_bg"),
                "caption": "Bears ashes on Fare Thee Well console - 2011 Queensland crash - son Starfinder Stanley",
                "caption_tag": "BEAR LIVES ON",
                "narration": "After Owsley died in an Australian car crash in twenty eleven, his son Starfinder carried Bear's ashes back to Chicago and set the urn right atop the Soldier Field mixing board."
            }
        ],

        # ======================================================================
        # ACT 9: SPHERE LIFTOFF, GD60 & FINAL GOODBYES (2023 - 2026)
        # ======================================================================
        [
            {
                "type": "typewriter_card",
                "default_dur": 4.0,
                "year": "2023 - 2026",
                "text": "INTO THE SPHERE AND ONE LAST BOW",
                "sub_text": "LAS VEGAS TO SAN FRANCISCO",
                "mode": "char",
                "images": [img(73)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(13, "00:00:30", "00:01:45", "act9_tw_sphere_bg"),
                "narration": ""
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(13, "00:02:00", "00:03:40", "act9_sphere_tech_live"),
                "header": "2024 TO 2025 - LAS VEGAS SPHERE",
                "sub_header": "Dead and Company Blast 710 Ashbury Into 16K Space",
                "transition": "zoom_punch",
                "narration": "When Phil Lesh refused to join Dead and Company, John Mayer stepped in alongside Bob, Mickey, and Bill--eventually launching Las Vegas's Sphere straight out of seven-ten Ashbury Street into orbit."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.0,
                "grid_images": [img(73), img(76), img(74), img(169)],
                "transition": "push_left",
                "header": "SPHERE RESIDENCIES AND UNCLE SAM ANIMATIONS",
                "sub_header": "Haight Ashbury Liftoff - White Beard Bobby - John Mayer",
                "backdrop_video_id": cut_clip(13, "00:05:00", "00:06:20", "act9_sphere_quad_bg"),
                "caption": "710 Ashbury launch - giant Uncle Sam screen - 2025 Sphere Bobby - Mayer rehearsals",
                "caption_tag": "DEAD FOREVER",
                "narration": "Across thirty shows in twenty twenty-four and eighteen more in twenty twenty-five, wraparound Uncle Sam skeletons towered sixteen stories above Vegas."
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(33), img(113)],
                "right": [img(230), img(231)],
                "transition": "slide_down",
                "header": "2024 - HONORS AND FAREWELL TO PHIL LESH",
                "sub_header": "Bill Walton Passes - Kennedy Honors - Phil Dies at 84",
                "backdrop_video_id": cut_clip(135, "00:15:00", "00:16:20", "act9_phil_pass_bg"),
                "caption": "Bill Walton May 2024 - Kennedy Center Dec 2024 - Phils July 2024 show - Oct 25 2024 loss",
                "caption_tag": "2024 MILESTONES",
                "narration": "Twenty twenty-four brought triumph and heartbreak: Bill Walton passed in May, Phil Lesh died at eighty-four in October just weeks after scheduling secret sixty-year reunion rehearsals, and December saw the survivors accept the Kennedy Center Honors."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(168, "00:00:05", "00:01:45", "act9_musicares_live"),
                "header": "JANUARY 2025 - MUSICARES PERSONS OF THE YEAR",
                "sub_header": "Mickey Hart and Bobby Weir Laugh Accepting Lifetime Honor",
                "transition": "flash",
                "narration": "In January twenty twenty-five, MusiCares crowned the Grateful Dead Persons of the Year--and Mickey and Bobby still couldn't stop cracking jokes at the podium."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.2,
                "grid_images": [img(209), img(102), img(41), img(88)],
                "transition": "whip_right",
                "header": "AUGUST 2025 - GOLDEN GATE PARK 60TH",
                "sub_header": "60000 Fans Witness Bob Weirs Secret Final Three Concerts",
                "backdrop_video_id": cut_clip(101, "00:04:00", "00:05:20", "act9_gd60_quad_bg"),
                "caption": "MusiCares 2025 - Golden Gate Park 60th - Billy Strings and Trey - Enjoying the Ride",
                "caption_tag": "GD60 SAN FRANCISCO",
                "narration": "That August, sixty thousand Deadheads packed Golden Gate Park for their sixtieth birthday alongside Billy Strings and Trey Anastasio--unaware Bobby Weir had just started cancer treatment weeks earlier and was playing his final concerts."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(46, "00:02:00", "00:03:45", "act9_bob_final_touch_live"),
                "header": "AUGUST 3 2025 - BOB WEIRS FINAL ENCORE",
                "sub_header": "We Will Survive Rings Out One Last Time Under the Fog",
                "transition": "crossfade",
                "narration": "On August third, twenty twenty-five, leaning into Touch of Grey under San Francisco fog, Bob Weir sang We will get by one final time onstage."
            },
            {
                "type": "split",
                "default_dur": 6.2,
                "left": [img(82), img(83)],
                "right": [img(131), img(42)],
                "transition": "dip_black",
                "header": "NOV 2025 TO JAN 2026 - DONNA AND BOBBY PASS",
                "sub_header": "Two Voices Silenced at 78 Within Nine Weeks",
                "backdrop_video_id": cut_clip(142, "00:04:00", "00:05:20", "act9_donna_bobby_bg"),
                "caption": "Muscle Shoals Donna - Nov 2 2025 passing - Mystic Theatre tribute - Jan 10 2026 Bobby",
                "caption_tag": "END OF A CHAPTER",
                "narration": "Three months later on November second, twenty twenty-five, Donna Jean Godchaux died in Nashville at seventy-eight. Just nine weeks after that, on January tenth, twenty twenty-six, Bob Weir passed peacefully at seventy-eight."
            },
            {
                "type": "video_broadcast",
                "default_dur": 8.0,
                "clip_lead_in": 8.2,
                "clip_lead_out": 4.2,
                "video_id": cut_clip(113, "00:35:00", "00:36:45", "act9_mayer_ripple_live"),
                "header": "JANUARY 17 2026 - BOBBY WEIR HOMECOMING",
                "sub_header": "John Mayer Strums Ripple for 25000 Grieving Deadheads",
                "transition": "dip_white",
                "narration": "One week later, a Steal Your Face tour bus led Bobby's hearse down Market Street to Civic Center Plaza, where John Mayer stripped everything down to acoustic Ripple."
            },
            {
                "type": "quad_grid",
                "default_dur": 6.4,
                "grid_images": [img(86), img(136), img(170), img(196)],
                "transition": "push_right",
                "header": "TIE DYE SKYLINE AND LAST SURVIVING DRUMMERS",
                "sub_header": "John Mayer Sings Ripple - Mickey and Bill Remain",
                "backdrop_video_id": cut_clip(254, "00:25:00", "00:26:20", "act9_homecoming_quad_bg"),
                "caption": "Empire State tie dye - Civic Center crowd - Mayer singing Ripple - Mickey and Bill 2026",
                "caption_tag": "THE FINAL TWO",
                "narration": "As John Mayer strummed Ripple beside Joan Baez, drummers Mickey Hart and Bill Kreutzmann stood as the last surviving core members of America's strangest musical outlaw clan."
            },
            {
                "type": "quote_card",
                "default_dur": 5.0,
                "images": [img(259)],
                "quote": "Such a long long time to be gone - and a short time to be there",
                "speaker": "Robert Hunter - Box of Rain",
                "mode": "word",
                "transition": "slide_up",
                "backdrop_video_id": cut_clip(28, "00:00:30", "00:01:45", "act9_quote_hunter_bg"),
                "narration": "Every crazy story turned out to be true."
            },
            {
                "type": "spotlight",
                "default_dur": 5.4,
                "images": [img(99), img(126)],
                "transition": "crossfade",
                "header": "NEXT GENERATION AND UC SANTA CRUZ ARCHIVE",
                "sub_header": "Grahame Lesh Carries the Bass - Vault Preserved Forever",
                "backdrop_video_id": cut_clip(39, "00:00:10", "00:01:35", "act9_ucsc_archive_bg"),
                "caption": "Grahame Lesh Terrapin Roadshow 2026 - UC Santa Cruz McHenry Library Dead Archive",
                "caption_tag": "NOT FADE AWAY",
                "narration": "From CIA hospital trips and spiked Playboy coffee to sixty years of live lightning, the Grateful Dead never tried to play it safe--and somehow, the music never stopped."
            },
            {
                "type": "typewriter_card",
                "default_dur": 5.0,
                "year": "1959 - 2026",
                "text": "THE MUSIC NEVER STOPPED",
                "sub_text": "GRATEFUL DEAD",
                "mode": "char",
                "images": [img(260)],
                "transition": "dip_black",
                "backdrop_video_id": cut_clip(60, "00:00:20", "00:01:40", "act9_outro_tw_bg"),
                "narration": ""
            }
        ]
    ]


def main():
    parser = argparse.ArgumentParser(description="Documentary Pipeline Generator.")
    parser.add_argument("--videos-json", default="youtube_metadata.json",
                        help="JSON file containing source videos with 'idx', 'title', 'url' (default: youtube_metadata.json)")
    parser.add_argument("--images", default="downloaded_images",
                        help="Folder containing images sorted alphabetically (default: downloaded_images)")
    parser.add_argument("--clips-dir", default="clips",
                        help="Folder containing downloaded video clips (default: clips)")
    parser.add_argument("--prev-clips-dir", default=None,
                        help="Previous clips folder to resume progress from (copies valid clips before downloading missing ones)")
    parser.add_argument("--output", default="documentary.mp4",
                        help="Output video filename (default: documentary.mp4)")
    parser.add_argument("--kokoro-dir", default="kokoro_voice",
                        help="Folder containing kokoro-v1.0.onnx and voices-v1.0.bin (default: kokoro_voice)")
    parser.add_argument("--voice", default="bm_george",
                        help="Kokoro voice name (default: bm_george)")
    parser.add_argument("--voice-speed", type=float, default=1.03,
                        help="Speech rate speed factor (default: 1.03)")
    parser.add_argument("--voice-workers", type=int, default=4,
                        help="Number of parallel Kokoro TTS worker processes (default: 4)")
    parser.add_argument("--video-lead-in", type=float, default=8.2,
                        help="Lead-in concert video audio buffer before narration begins (default: 8.2s)")
    parser.add_argument("--video-lead-out", type=float, default=4.2,
                        help="Lead-out concert video audio swell buffer after narration ends (default: 4.2s)")
    parser.add_argument("--no-audio", action="store_true",
                        help="Skip Kokoro TTS synthesis")
    parser.add_argument("-d", "--download-clips", dest="download_clips", action="store_true", default=True,
                        help="Download live concert video slices using yt-dlp before asserting integrity (enabled by default)")
    parser.add_argument("--no-download", "--skip-download", dest="download_clips", action="store_false",
                        help="Skip yt-dlp downloading and require clips to already exist in --clips-dir")
    parser.add_argument("--width", type=int, default=1920, help="Video width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Video height (default: 1080)")
    parser.add_argument("--fps", type=int, default=30, help="Video framerate (default: 30)")
    parser.add_argument("--act", type=int, default=None, help="Render single act index for preview")
    parser.add_argument("--fast", action="store_true", help="Fast preview mode (halves scene duration)")
    parser.add_argument("--render-workers", type=int, default=None, help="Scene render worker count")

    args = parser.parse_args()

    init_assets(image_dir=args.images, videos_json_path=args.videos_json)

    story_acts = build_story_manifest()

    print(f"[STATUS] Generated {len(VIDEO_CLIPS_CATALOG)} dynamic clip slices across {len(story_acts)} story acts.")

    build_documentary_pipeline(
        story_acts=story_acts,
        video_catalog=VIDEO_CLIPS_CATALOG,
        image_dir=args.images,
        clips_dir=args.clips_dir,
        prev_clips_dir=args.prev_clips_dir,
        output_file=args.output,
        kokoro_dir=args.kokoro_dir,
        voice=args.voice,
        voice_speed=args.voice_speed,
        width=args.width,
        height=args.height,
        fps=args.fps,
        selected_act=args.act,
        fast_mode=args.fast,
        generate_audio=not args.no_audio,
        download_clips=args.download_clips,
        voice_workers=args.voice_workers,
        render_workers=args.render_workers,
        video_lead_in_sec=args.video_lead_in,
        video_lead_out_sec=args.video_lead_out
    )


if __name__ == "__main__":
    main()