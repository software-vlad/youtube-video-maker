#!/usr/bin/env python3
"""
The Gambler's Dead Man Hand — Pure Node.js Western Gothic Animated Short & Music Video
======================================================================================
Uses pure native Node.js + @napi-rs/canvas (Google Skia) + multi-core worker_threads + FFmpeg.
NO Chromium, NO Puppeteer, NO browser!

Usage:
  python build_and_run.py                         # Build + render 1080p MP4 (multi-core)
  python build_and_run.py --mapping song_mapping.json --audio song.mp3
  python build_and_run.py --preview --start 30 --duration 20   # Fast 540p@24fps test clip
  python build_and_run.py --storyboard --output contact_sheet.png  # Master graphic novel storyboard contact sheet
  python build_and_run.py --still 61.5 --output frame.png     # Instant single 1080p PNG frame
  python build_and_run.py --fps 60                # Silky 60fps 1080p render
  python build_and_run.py --build-only            # Only generate the Node project directory
  python build_and_run.py --export-svg ./svgs     # Export 16 Western vector SVGs
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

PACKAGE_JSON = r"""{
  "name": "dead-mans-hand-mv",
  "version": "2.0.0",
  "description": "The Gambler's Dead Man Hand — Pure Node.js Western Gothic Music Video",
  "type": "module",
  "scripts": {
    "preview": "node render.mjs --preview --output preview_mv.mp4",
    "render": "node render.mjs --output dead_mans_hand_mv.mp4",
    "storyboard": "node render.mjs --storyboard --output storyboard_contact_sheet.png"
  },
  "dependencies": {
    "@napi-rs/canvas": "^1.1.1"
  }
}"""

DATA_JS = r"""// 24 Google Fonts, 14 Palettes, 110 Word Mappings, 32 Storyboard Scenes, and 16 Vector SVG Illustrations.

export const GOOGLE_FONTS = [
  ['Rye', null], ['Smokum', null], ['Sancreek', null], ['Ewert', null],
  ['Pirata One', null], ['Creepster', null], ['UnifrakturMaguntia', null], ['IM Fell English SC', null],
  ['Cinzel Decorative', '700'], ['Abril Fatface', null], ['Special Elite', null], ['Fraunces', '700'],
  ['Ultra', null], ['Bungee Shade', null], ['Righteous', null], ['Lobster', null],
  ['Monoton', null], ['Playfair Display', '700'], ['Corben', '700'], ['Shrikhand', null],
  ['Berkshire Swash', null], ['Fascinate Inline', null], ['Limelight', null], ['Henny Penny', null]
];

export const WORD_PALETTES = {
  blood_crimson: ['#fff0f0', '#c8102e', '#1c0406', '#5c040c', '#ff283c'],
  molten_gold: ['#fffae6', '#e09810', '#261204', '#743c04', '#ffcb35'],
  obsidian_spade: ['#eef0f8', '#222838', '#080a10', '#101420', '#66789c'],
  joker_venom: ['#f2ffe6', '#48c41c', '#102406', '#20500c', '#80fa40'],
  emerald_felt: ['#e8fff0', '#128844', '#041a0c', '#0a3c1c', '#2ed070'],
  whiskey_amber: ['#fff6e6', '#cc6412', '#241004', '#602404', '#ff9030'],
  ghostly_violet: ['#f6ecff', '#9036dc', '#140620', '#3e1060', '#c270f8'],
  storm_lightning: ['#f0f6ff', '#3c94f0', '#061222', '#10284e', '#84beff'],
  bone_parchment: ['#fffcf2', '#cbb088', '#20160c', '#4e3a22', '#ecd2a8'],
  dead_charcoal: ['#dedede', '#444444', '#0e0e0e', '#1e1e1e', '#848484'],
  flintlock_iron: ['#eef2f6', '#667684', '#12161a', '#262f36', '#9eb2be'],
  dawn_horizon: ['#fff2dc', '#f86030', '#280a02', '#6c1806', '#ff9858'],
  hellfire_smoke: ['#fff2dc', '#df3810', '#200602', '#541006', '#ff6420'],
  phantom_cyan: ['#e6ffff', '#1ac8d8', '#061c20', '#0e4248', '#40f0ff']
};

export const PALETTE_KEYS = Object.keys(WORD_PALETTES);

export const WORD_MAP = {
  black: ['Pirata One', 'dead_charcoal', 'shadow_fade', 1.25, 'gradient_v', 'black_cat'],
  cat: ['Creepster', 'obsidian_spade', 'cat_pounce', 1.35, 'gradient_v', 'black_cat'],
  crossed: ['Special Elite', 'bone_parchment', 'stamp_slam', 1.15, 'gradient_v', null],
  road: ['Rye', 'bone_parchment', 'stamp_slam', 1.25, 'gradient_v', 'crossroads_sign'],
  night: ['Cinzel Decorative', 'obsidian_spade', 'shadow_fade', 1.30, 'gradient_v', null],
  shadow: ['UnifrakturMaguntia', 'obsidian_spade', 'smoke_rise', 1.30, 'gradient_v', 'stranger_devil'],
  cold: ['IM Fell English SC', 'storm_lightning', 'frost_shiver', 1.25, 'gradient_v', null],
  bright: ['Fraunces', 'molten_gold', 'sparkle_flint', 1.30, 'gradient_v', null],
  crossroads: ['Rye', 'bone_parchment', 'stamp_slam', 1.35, 'gradient_v', 'crossroads_sign'],
  'wood-smoke': ['Smokum', 'whiskey_amber', 'smoke_rise', 1.30, 'gradient_v', null],
  curls: ['Berkshire Swash', 'whiskey_amber', 'smoke_rise', 1.25, 'gradient_v', null],
  whiskey: ['Smokum', 'whiskey_amber', 'whiskey_vortex', 1.35, 'gradient_v', 'whiskey_tumbler'],
  swirls: ['Berkshire Swash', 'whiskey_amber', 'whiskey_vortex', 1.25, 'gradient_v', 'whiskey_tumbler'],
  twirls: ['Berkshire Swash', 'whiskey_amber', 'whiskey_vortex', 1.25, 'gradient_v', null],
  boots: ['Rye', 'bone_parchment', 'stamp_slam', 1.35, 'gradient_v', null],
  kick: ['Ultra', 'blood_crimson', 'stamp_slam', 1.35, 'gradient_v', null],
  saloon: ['Sancreek', 'whiskey_amber', 'stamp_slam', 1.35, 'gradient_v', 'saloon_batwing_doors'],
  door: ['Rye', 'bone_parchment', 'stamp_slam', 1.25, 'gradient_v', 'saloon_batwing_doors'],
  spurs: ['Ewert', 'flintlock_iron', 'sparkle_flint', 1.35, 'gradient_v', null],
  scrape: ['Special Elite', 'flintlock_iron', 'stamp_slam', 1.25, 'gradient_v', null],
  floor: ['Smokum', 'bone_parchment', 'stamp_slam', 1.20, 'gradient_v', null],
  stranger: ['Pirata One', 'ghostly_violet', 'shadow_fade', 1.40, 'gradient_v', 'stranger_devil'],
  shuffles: ['Special Elite', 'emerald_felt', 'card_riffle', 1.25, 'gradient_v', 'card_dead_mans_hand'],
  'green-felt': ['Fraunces', 'emerald_felt', 'stamp_slam', 1.30, 'gradient_v', null],
  deck: ['Rye', 'bone_parchment', 'card_riffle', 1.30, 'gradient_v', 'card_dead_mans_hand'],
  sweat: ['IM Fell English SC', 'storm_lightning', 'frost_shiver', 1.25, 'gradient_v', null],
  neck: ['Special Elite', 'bone_parchment', 'stamp_slam', 1.20, 'gradient_v', null],
  spade: ['Cinzel Decorative', 'obsidian_spade', 'stamp_slam', 1.40, 'gradient_v', 'spade_ace_crest'],
  aces: ['Rye', 'molten_gold', 'stamp_slam', 1.45, 'gradient_v', 'card_ace_spades'],
  twin: ['IM Fell English SC', 'obsidian_spade', 'stamp_slam', 1.25, 'gradient_v', null],
  eights: ['Ewert', 'obsidian_spade', 'stamp_slam', 1.45, 'gradient_v', 'card_eight_spades'],
  sealing: ['Special Elite', 'blood_crimson', 'stamp_slam', 1.25, 'gradient_v', null],
  gamblers: ['Smokum', 'whiskey_amber', 'stamp_slam', 1.30, 'gradient_v', null],
  fates: ['Pirata One', 'blood_crimson', 'stamp_slam', 1.40, 'gradient_v', 'devils_wheel'],
  joker: ['Creepster', 'joker_venom', 'venom_twitch', 1.50, 'gradient_v', 'card_joker'],
  laughs: ['Creepster', 'joker_venom', 'venom_twitch', 1.35, 'gradient_v', 'card_joker'],
  beneath: ['Special Elite', 'dead_charcoal', 'shadow_fade', 1.20, 'gradient_v', null],
  sleeve: ['Special Elite', 'dead_charcoal', 'shadow_fade', 1.25, 'gradient_v', null],
  tricks: ['Fascinate Inline', 'joker_venom', 'venom_twitch', 1.30, 'gradient_v', null],
  believe: ['Cinzel Decorative', 'ghostly_violet', 'spectral_pulse', 1.30, 'gradient_v', null],
  silver: ['Fraunces', 'flintlock_iron', 'gold_stack', 1.35, 'gradient_v', 'silver_dollar'],
  dollars: ['Ultra', 'flintlock_iron', 'gold_stack', 1.40, 'gradient_v', 'silver_dollar'],
  stack: ['Rye', 'molten_gold', 'gold_stack', 1.30, 'gradient_v', 'silver_dollar'],
  high: ['Cinzel Decorative', 'molten_gold', 'gold_stack', 1.30, 'gradient_v', null],
  lamplight: ['Fraunces', 'whiskey_amber', 'sparkle_flint', 1.35, 'gradient_v', null],
  eye: ['Pirata One', 'molten_gold', 'sparkle_flint', 1.35, 'gradient_v', null],
  ante: ['Smokum', 'molten_gold', 'stamp_slam', 1.30, 'gradient_v', null],
  cut: ['Ultra', 'flintlock_iron', 'stamp_slam', 1.35, 'gradient_v', null],
  pack: ['Rye', 'bone_parchment', 'stamp_slam', 1.30, 'gradient_v', 'card_dead_mans_hand'],
  turning: ['Special Elite', 'blood_crimson', 'stamp_slam', 1.25, 'gradient_v', null],
  back: ['Ultra', 'blood_crimson', 'stamp_slam', 1.35, 'gradient_v', null],
  dead: ['Pirata One', 'blood_crimson', 'stamp_slam', 1.55, 'gradient_v', 'spade_ace_crest'],
  man: ['Rye', 'bone_parchment', 'stamp_slam', 1.40, 'gradient_v', 'cowboy_drifter'],
  hand: ['Rye', 'molten_gold', 'stamp_slam', 1.55, 'gradient_v', 'card_dead_mans_hand'],
  gleam: ['Fraunces', 'storm_lightning', 'sparkle_flint', 1.35, 'gradient_v', null],
  play: ['Smokum', 'molten_gold', 'stamp_slam', 1.35, 'gradient_v', null],
  stakes: ['Ultra', 'blood_crimson', 'stamp_slam', 1.45, 'gradient_v', 'silver_dollar'],
  grins: ['Creepster', 'joker_venom', 'venom_twitch', 1.45, 'gradient_v', 'card_joker'],
  wins: ['Cinzel Decorative', 'molten_gold', 'stamp_slam', 1.35, 'gradient_v', null],
  clean: ['Special Elite', 'bone_parchment', 'stamp_slam', 1.30, 'gradient_v', null],
  all: ['Ultra', 'molten_gold', 'stamp_slam', 1.40, 'gradient_v', null],
  fold: ['Smokum', 'dead_charcoal', 'stamp_slam', 1.40, 'gradient_v', null],
  soul: ['UnifrakturMaguntia', 'ghostly_violet', 'spectral_pulse', 1.50, 'gradient_v', null],
  bought: ['Special Elite', 'blood_crimson', 'stamp_slam', 1.30, 'gradient_v', null],
  sold: ['Ultra', 'blood_crimson', 'stamp_slam', 1.45, 'gradient_v', null],
  crimson: ['Cinzel Decorative', 'blood_crimson', 'blood_drip', 1.35, 'gradient_v', 'crimson_candle'],
  tallow: ['IM Fell English SC', 'blood_crimson', 'blood_drip', 1.30, 'gradient_v', 'crimson_candle'],
  burns: ['Ultra', 'hellfire_smoke', 'sparkle_flint', 1.35, 'gradient_v', 'crimson_candle'],
  low: ['Special Elite', 'dead_charcoal', 'shadow_fade', 1.25, 'gradient_v', null],
  dealer: ['Pirata One', 'dead_charcoal', 'shadow_fade', 1.35, 'gradient_v', 'stranger_devil'],
  moves: ['Special Elite', 'dead_charcoal', 'shadow_fade', 1.20, 'gradient_v', null],
  slow: ['IM Fell English SC', 'dead_charcoal', 'shadow_fade', 1.30, 'gradient_v', null],
  queen: ['Cinzel Decorative', 'blood_crimson', 'blood_drip', 1.45, 'gradient_v', 'card_queen_diamonds'],
  diamonds: ['Fraunces', 'blood_crimson', 'blood_drip', 1.40, 'gradient_v', 'card_queen_diamonds'],
  bleeds: ['Creepster', 'blood_crimson', 'blood_drip', 1.40, 'gradient_v', 'card_queen_diamonds'],
  red: ['Ultra', 'blood_crimson', 'blood_drip', 1.45, 'gradient_v', null],
  whispers: ['UnifrakturMaguntia', 'ghostly_violet', 'spectral_pulse', 1.35, 'gradient_v', null],
  leaps: ['Smokum', 'obsidian_spade', 'cat_pounce', 1.30, 'gradient_v', 'black_cat'],
  keg: ['Rye', 'whiskey_amber', 'stamp_slam', 1.30, 'gradient_v', 'whiskey_tumbler'],
  beg: ['Special Elite', 'dead_charcoal', 'stamp_slam', 1.25, 'gradient_v', null],
  'five-card': ['Ewert', 'emerald_felt', 'stamp_slam', 1.35, 'gradient_v', 'card_dead_mans_hand'],
  stud: ['Ultra', 'emerald_felt', 'stamp_slam', 1.35, 'gradient_v', null],
  midnight: ['Pirata One', 'obsidian_spade', 'spectral_pulse', 1.40, 'gradient_v', 'clock_midnight'],
  bell: ['Cinzel Decorative', 'molten_gold', 'spectral_pulse', 1.40, 'gradient_v', 'clock_midnight'],
  breath: ['IM Fell English SC', 'storm_lightning', 'frost_shiver', 1.30, 'gradient_v', null],
  short: ['Special Elite', 'bone_parchment', 'stamp_slam', 1.20, 'gradient_v', null],
  hell: ['Creepster', 'hellfire_smoke', 'sparkle_flint', 1.50, 'gradient_v', 'devils_wheel'],
  push: ['Ultra', 'molten_gold', 'stamp_slam', 1.35, 'gradient_v', null],
  gold: ['Ultra', 'molten_gold', 'gold_stack', 1.45, 'gradient_v', 'silver_dollar'],
  chip: ['Rye', 'molten_gold', 'gold_stack', 1.35, 'gradient_v', null],
  across: ['Special Elite', 'bone_parchment', 'stamp_slam', 1.25, 'gradient_v', null],
  count: ['Special Elite', 'bone_parchment', 'stamp_slam', 1.20, 'gradient_v', null],
  heavy: ['Ultra', 'dead_charcoal', 'stamp_slam', 1.30, 'gradient_v', null],
  cost: ['Pirata One', 'blood_crimson', 'stamp_slam', 1.40, 'gradient_v', null],
  clubs: ['Cinzel Decorative', 'obsidian_spade', 'stamp_slam', 1.40, 'gradient_v', 'card_eight_clubs'],
  dark: ['Pirata One', 'obsidian_spade', 'shadow_fade', 1.35, 'gradient_v', null],
  flintlock: ['Smokum', 'flintlock_iron', 'sparkle_flint', 1.45, 'gradient_v', 'flintlock_pistol'],
  strikes: ['Ultra', 'hellfire_smoke', 'sparkle_flint', 1.35, 'gradient_v', 'flintlock_pistol'],
  spark: ['Fraunces', 'molten_gold', 'sparkle_flint', 1.45, 'gradient_v', 'flintlock_pistol'],
  flip: ['Special Elite', 'emerald_felt', 'card_riffle', 1.30, 'gradient_v', 'card_ace_spades'],
  final: ['Cinzel Decorative', 'blood_crimson', 'stamp_slam', 1.35, 'gradient_v', null],
  card: ['Rye', 'bone_parchment', 'stamp_slam', 1.35, 'gradient_v', 'card_ace_spades'],
  show: ['Ultra', 'molten_gold', 'stamp_slam', 1.35, 'gradient_v', null],
  thunder: ['Pirata One', 'storm_lightning', 'lightning_flash', 1.50, 'gradient_v', null],
  blow: ['Ultra', 'storm_lightning', 'lightning_flash', 1.40, 'gradient_v', null],
  'six-string': ['Sancreek', 'molten_gold', 'guitar_strum', 1.40, 'gradient_v', 'resonator_guitar'],
  pickers: ['Smokum', 'molten_gold', 'guitar_strum', 1.35, 'gradient_v', 'resonator_guitar'],
  draw: ['Ultra', 'flintlock_iron', 'stamp_slam', 1.35, 'gradient_v', null],
  steel: ['Cinzel Decorative', 'flintlock_iron', 'sparkle_flint', 1.45, 'gradient_v', 'resonator_guitar'],
  break: ['Ultra', 'molten_gold', 'stamp_slam', 1.45, 'gradient_v', 'devils_wheel'],
  devil: ['Creepster', 'blood_crimson', 'spectral_pulse', 1.55, 'gradient_v', 'devils_wheel'],
  wheel: ['Ewert', 'hellfire_smoke', 'stamp_slam', 1.50, 'gradient_v', 'devils_wheel'],
  wood: ['Smokum', 'bone_parchment', 'stamp_slam', 1.35, 'gradient_v', null],
  stone: ['Cinzel Decorative', 'flintlock_iron', 'stamp_slam', 1.40, 'gradient_v', null],
  standing: ['Special Elite', 'dead_charcoal', 'stamp_slam', 1.30, 'gradient_v', 'cowboy_drifter'],
  alone: ['Pirata One', 'obsidian_spade', 'shadow_fade', 1.45, 'gradient_v', 'cowboy_drifter'],
  twelve: ['Cinzel Decorative', 'molten_gold', 'stamp_slam', 1.45, 'gradient_v', 'clock_midnight'],
  lightning: ['Pirata One', 'storm_lightning', 'lightning_flash', 1.55, 'gradient_v', null],
  dust: ['Smokum', 'whiskey_amber', 'smoke_rise', 1.35, 'gradient_v', null],
  pick: ['Ultra', 'molten_gold', 'guitar_strum', 1.40, 'gradient_v', 'resonator_guitar'],
  fast: ['Ultra', 'storm_lightning', 'stamp_slam', 1.40, 'gradient_v', null],
  fall: ['Pirata One', 'blood_crimson', 'stamp_slam', 1.45, 'gradient_v', null],
  hard: ['Ultra', 'blood_crimson', 'stamp_slam', 1.55, 'gradient_v', null],
  outrun: ['Rye', 'storm_lightning', 'gallop_surge', 1.40, 'gradient_v', 'galloping_horse'],
  runs: ['Smokum', 'obsidian_spade', 'gallop_surge', 1.35, 'gradient_v', 'black_cat'],
  free: ['Fraunces', 'dawn_horizon', 'gallop_surge', 1.50, 'gradient_v', 'black_cat'],
  ride: ['Rye', 'dawn_horizon', 'gallop_surge', 1.55, 'gradient_v', 'galloping_horse'],
  on: ['Ultra', 'dawn_horizon', 'gallop_surge', 1.55, 'gradient_v', 'galloping_horse']
};

function hashWord(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function resolveWordStyle(rawWord, stanzaIdx) {
  const clean = (rawWord || '').replace(/[^a-zA-Z-]/g, '').toLowerCase();
  let style = WORD_MAP[clean];
  if (!style) {
    const h = hashWord(clean || 'spade');
    style = [
      GOOGLE_FONTS[h % GOOGLE_FONTS.length][0],
      PALETTE_KEYS[h % PALETTE_KEYS.length],
      'stamp_slam', 1.20, 'gradient_v', null
    ];
  }
  return style;
}

export function buildActs(durationSec) {
  const safeDur = Math.max(270, Number.isFinite(durationSec) ? durationSec : 280);
  return [
    { id: 0, name: "ACT I: Crossroads Storm", start: 0.00, end: 10.50, scene: "storm_crossroads", mood: "dark_indigo", cam: { z: 1.04, panX: 0.0, panY: 0.02, dutch: 0 } },
    { id: 1, name: "ACT I: The Rider & Title Card", start: 10.50, end: 21.50, scene: "rider_arrival", mood: "amber_fog", cam: { z: 1.06, panX: 0.0, panY: 0.0, dutch: 0 } },
    { id: 2, name: "ACT I: Eyes in the Dust", start: 21.50, end: 30.89, scene: "black_cat_stalk", mood: "lunar_blue", cam: { z: 1.12, panX: 0.0, panY: -0.02, dutch: -1.5 } },
    { id: 3, name: "ACT II: Black Cat Crosses Road", start: 30.89, end: 38.49, scene: "black_cat_cross", mood: "lunar_blue", cam: { z: 1.14, panX: 0.02, panY: 0.0, dutch: 1.5 } },
    { id: 4, name: "ACT II: Wood-Smoke Curls", start: 38.49, end: 42.76, scene: "smoke_curls", mood: "warm_amber", cam: { z: 1.08, panX: 0.0, panY: -0.02, dutch: 0 } },
    { id: 5, name: "ACT II: Whiskey Swirls & Twirls", start: 42.76, end: 46.07, scene: "whiskey_bar", mood: "warm_amber", cam: { z: 1.16, panX: 0.0, panY: 0.02, dutch: -2 } },
    { id: 6, name: "ACT II: Boots Kick Saloon Door", start: 46.07, end: 49.73, scene: "boots_saloon_door", mood: "dust_explosion", cam: { z: 1.12, panX: 0.0, panY: 0.02, dutch: 0 } },
    { id: 7, name: "ACT II: Spurs Scrape The Floor", start: 49.73, end: 53.42, scene: "spurs_scraping", mood: "wood_interior", cam: { z: 1.18, panX: 0.0, panY: 0.03, dutch: -2.5 } },
    { id: 8, name: "ACT II: Stranger Shuffles Deck", start: 53.42, end: 57.20, scene: "stranger_shuffles", mood: "emerald_shadow", cam: { z: 1.12, panX: -0.02, panY: 0.0, dutch: 2 } },
    { id: 9, name: "ACT II: Cold Sweat Down My Neck", start: 57.20, end: 61.10, scene: "cold_sweat", mood: "dutch_noir", cam: { z: 1.22, panX: 0.0, panY: -0.02, dutch: -4 } },
    { id: 10, name: "ACT II: Aces, Twin Eights & Fates", start: 61.10, end: 68.49, scene: "deal_dead_mans_hand", mood: "crimson_fate", cam: { z: 1.14, panX: 0.0, panY: 0.01, dutch: 0 } },
    { id: 11, name: "ACT II: Joker Laughs In Sleeve", start: 68.49, end: 74.99, scene: "joker_sleeve", mood: "venom_green", cam: { z: 1.16, panX: 0.02, panY: 0.0, dutch: 2.5 } },
    { id: 12, name: "ACT II: Silver Dollars Stack High", start: 74.99, end: 79.50, scene: "silver_dollars", mood: "metallic_silver", cam: { z: 1.12, panX: 0.0, panY: 0.02, dutch: -1.5 } },
    { id: 13, name: "ACT II: Lamplight In His Eye", start: 79.50, end: 83.24, scene: "lamplight_eye", mood: "burning_amber", cam: { z: 1.20, panX: 0.0, panY: 0.0, dutch: 0 } },
    { id: 14, name: "ACT II: Cut The Pack — No Turning Back", start: 83.24, end: 88.90, scene: "ante_up_cut", mood: "trap_locked", cam: { z: 1.12, panX: 0.0, panY: 0.01, dutch: 2.5 } },
    { id: 15, name: "ACT III: CHORUS 1 — Dead Man's Hand!", start: 88.90, end: 107.27, scene: "chorus_showdown_1", mood: "comic_split_fire", cam: { z: 1.02, panX: 0.0, panY: 0.0, dutch: 0 } },
    { id: 16, name: "ACT IV: SOLO 1 — Ghost Gamblers", start: 107.27, end: 131.08, scene: "solo_ghost_gamblers", mood: "liminal_storm", cam: { z: 1.08, panX: 0.02, panY: 0.0, dutch: -2 } },
    { id: 17, name: "ACT V: Crimson Tallow Burns Low", start: 131.08, end: 138.28, scene: "crimson_tallow", mood: "blood_wax", cam: { z: 1.15, panX: 0.0, panY: 0.02, dutch: 1.5 } },
    { id: 18, name: "ACT V: Bleeding Queen of Diamonds", start: 138.28, end: 144.89, scene: "bleeding_queen", mood: "ghostly_whispers", cam: { z: 1.16, panX: 0.0, panY: 0.01, dutch: -1.5 } },
    { id: 19, name: "ACT V: Black Cat Leaps On Keg", start: 144.89, end: 148.89, scene: "cat_on_keg", mood: "eerie_quiet", cam: { z: 1.12, panX: -0.02, panY: 0.0, dutch: 2 } },
    { id: 20, name: "ACT V: Midnight Bell & Hellfire", start: 148.89, end: 152.47, scene: "midnight_bell", mood: "hellfire_pulse", cam: { z: 1.12, panX: 0.0, panY: -0.02, dutch: 0 } },
    { id: 21, name: "ACT V: Last Gold Chip & Heavy Cost", start: 152.47, end: 156.66, scene: "gold_chip_scales", mood: "soul_scale", cam: { z: 1.15, panX: 0.0, panY: 0.02, dutch: -2 } },
    { id: 22, name: "ACT V: Clubs, Aces & Flintlock Spark", start: 156.66, end: 160.28, scene: "flintlock_spark", mood: "spark_flash", cam: { z: 1.16, panX: 0.02, panY: 0.0, dutch: 2.5 } },
    { id: 23, name: "ACT V: Final Card Flip & Thunder", start: 160.28, end: 167.64, scene: "final_card_thunder", mood: "storm_rupture", cam: { z: 1.14, panX: 0.0, panY: -0.01, dutch: -2 } },
    { id: 24, name: "ACT V: Six-Strings Break Devil's Wheel", start: 167.64, end: 174.92, scene: "six_strings_shatter_wheel", mood: "sonic_resonance", cam: { z: 1.10, panX: 0.0, panY: 0.0, dutch: 2.5 } },
    { id: 25, name: "ACT VI: CHORUS 2 — The Saloon Shatters", start: 174.92, end: 190.37, scene: "chorus_saloon_blowout", mood: "flying_timber", cam: { z: 1.03, panX: 0.0, panY: 0.0, dutch: 0 } },
    { id: 26, name: "ACT VII: SOLO 2 — Cosmic Crossroads Duel", start: 190.37, end: 215.75, scene: "solo_cosmic_duel", mood: "devil_wraith_lightning", cam: { z: 1.08, panX: -0.02, panY: 0.0, dutch: -2.5 } },
    { id: 27, name: "ACT VIII: BRIDGE — Cards Hit Wood / Play Hard!", start: 215.75, end: 233.13, scene: "bridge_cards_hit_wood", mood: "rapid_montage", cam: { z: 1.14, panX: 0.0, panY: 0.02, dutch: 3 } },
    { id: 28, name: "ACT IX: FINAL CHORUS — Breaking The Curse", start: 233.13, end: 248.49, scene: "final_chorus_break_curse", mood: "golden_supernova", cam: { z: 1.03, panX: 0.0, panY: 0.0, dutch: 0 } },
    { id: 29, name: "ACT X: First Light Over Crossroads", start: 248.49, end: 256.43, scene: "dawn_aftermath", mood: "storm_clearing", cam: { z: 1.05, panX: 0.0, panY: -0.01, dutch: 0 } },
    { id: 30, name: "ACT X: Fold Deck, Black Cat & Ride On!", start: 256.43, end: 262.27, scene: "fold_deck_ride_on", mood: "dawn_gallop", cam: { z: 1.08, panX: 0.02, panY: 0.0, dutch: -1 } },
    { id: 31, name: "ACT X: Gallop Into Golden Sunrise", start: 262.27, end: Math.max(safeDur + 2, 285.0), scene: "sunrise_horizon_fin", mood: "golden_freedom", cam: { z: 1.04, panX: 0.02, panY: 0.0, dutch: 0 } }
  ];
}

const cPath = (cx, cy, r) => {
  const k = 0.55228475 * r;
  return `M ${cx},${cy - r} C ${cx + k},${cy - r} ${cx + r},${cy - k} ${cx + r},${cy} ` +
         `C ${cx + r},${cy + k} ${cx + k},${cy + r} ${cx},${cy + r} ` +
         `C ${cx - k},${cy + r} ${cx - r},${cy + k} ${cx - r},${cy} ` +
         `C ${cx - r},${cy - k} ${cx - k},${cy - r} ${cx},${cy - r} Z`;
};

export const SPRITE_SVG = {
  spade_ace_crest: [
    { d: 'M 50,15 C 68,36 84,54 75,72 C 67,83 55,83 50,78 C 45,83 33,83 25,72 C 16,54 32,36 50,15 Z', a: '#262a38', b: '#0e1018', sw: 3.5 },
    { d: 'M 50,70 L 44,87 L 56,87 Z', a: '#262a38', b: '#0e1018', sw: 2.5 },
    { d: cPath(50, 48, 12), a: '#ffffff', b: '#d0d8e8', sw: 2.0 },
    { d: cPath(45, 46, 3), a: '#12141c', sw: 0 },
    { d: cPath(55, 46, 3), a: '#12141c', sw: 0 },
    { d: 'M 46,55 L 54,55 L 53,58 L 47,58 Z', a: '#12141c', sw: 1.0 },
  ],
  black_cat: [
    { d: 'M 24,78 C 22,66 28,52 40,54 C 54,56 68,58 78,78 C 70,80 50,82 24,78 Z', a: '#1c1e28', b: '#08090e', sw: 3.0 },
    { d: cPath(24, 52, 11), a: '#1c1e28', b: '#08090e', sw: 2.5 },
    { d: 'M 16,46 L 20,34 L 26,44 Z', a: '#14161f', sw: 1.5 },
    { d: 'M 25,44 L 30,34 L 33,46 Z', a: '#14161f', sw: 1.5 },
    { d: cPath(20, 50, 2.5), a: '#ffd538', sw: 0 },
    { d: cPath(28, 50, 2.5), a: '#ffd538', sw: 0 },
    { d: 'M 78,74 C 88,68 94,52 88,40 C 85,35 80,38 82,44 C 85,54 80,64 74,72 Z', a: '#1c1e28', sw: 2.0 },
  ],
  card_ace_spades: [
    { d: 'M 25,12 L 75,12 C 78,12 80,14 80,17 L 80,83 C 80,86 78,88 75,88 L 25,88 C 22,88 20,86 20,83 L 20,17 C 20,14 22,12 25,12 Z', a: '#fffcf5', b: '#e8dcbe', sw: 3.0 },
    { d: 'M 50,32 C 60,46 70,58 64,68 C 58,74 53,73 50,70 C 47,73 42,74 36,68 C 30,58 40,46 50,32 Z', a: '#1e222e', b: '#0a0c12', sw: 2.2 },
    { d: 'M 50,66 L 46,76 L 54,76 Z', a: '#1e222e', b: '#0a0c12', sw: 1.5 },
  ],
  card_eight_spades: [
    { d: 'M 25,12 L 75,12 C 78,12 80,14 80,17 L 80,83 C 80,86 78,88 75,88 L 25,88 C 22,88 20,86 20,83 L 20,17 C 20,14 22,12 25,12 Z', a: '#fffcf5', b: '#e8dcbe', sw: 3.0 },
    ...[[38,30],[62,30],[38,44],[62,44],[38,58],[62,58],[38,72],[62,72]].map(([x, y]) => ({
      d: `M ${x},${y - 6} C ${x + 4},${y - 1} ${x + 6},${y + 3} ${x},${y + 6} C ${x - 6},${y + 3} ${x - 4},${y - 1} ${x},${y - 6} Z`, a: '#1a1c24', sw: 1.2
    }))
  ],
  card_eight_clubs: [
    { d: 'M 25,12 L 75,12 C 78,12 80,14 80,17 L 80,83 C 80,86 78,88 75,88 L 25,88 C 22,88 20,86 20,83 L 20,17 C 20,14 22,12 25,12 Z', a: '#fffcf5', b: '#e8dcbe', sw: 3.0 },
    ...[[38,30],[62,30],[38,44],[62,44],[38,58],[62,58],[38,72],[62,72]].map(([x, y]) => ({
      d: cPath(x, y, 4.5), a: '#1a1c24', sw: 1.2
    }))
  ],
  card_queen_diamonds: [
    { d: 'M 25,12 L 75,12 C 78,12 80,14 80,17 L 80,83 C 80,86 78,88 75,88 L 25,88 C 22,88 20,86 20,83 L 20,17 C 20,14 22,12 25,12 Z', a: '#fffcf5', b: '#e8dcbe', sw: 3.0 },
    { d: 'M 50,28 L 64,50 L 50,72 L 36,50 Z', a: '#d41432', b: '#8c0a1e', sw: 2.4 },
    { d: 'M 44,52 C 44,62 47,68 47,78 C 45,74 43,65 44,52 Z', a: '#ff2644', sw: 0, alpha: 0.85 },
  ],
  card_joker: [
    { d: 'M 25,12 L 75,12 C 78,12 80,14 80,17 L 80,83 C 80,86 78,88 75,88 L 25,88 C 22,88 20,86 20,83 L 20,17 C 20,14 22,12 25,12 Z', a: '#fffcf5', b: '#e4d8ba', sw: 3.0 },
    { d: 'M 35,32 C 30,22 45,20 50,30 C 55,20 70,22 65,32 C 60,42 40,42 35,32 Z', a: '#48c218', b: '#1e680a', sw: 2.0 },
    { d: cPath(50, 48, 14), a: '#fff0f4', b: '#e8c4cc', sw: 2.0 },
    { d: 'M 40,54 Q 50,66 60,54 Q 50,58 40,54 Z', a: '#ba1428', sw: 1.5 },
  ],
  stranger_devil: [
    { d: 'M 36,36 L 38,14 L 62,14 L 64,36 Z', a: '#181422', b: '#08060c', sw: 3.0 },
    { d: 'M 30,36 L 70,36 L 68,40 L 32,40 Z', a: '#2a2236', sw: 2.2 },
    { d: 'M 40,40 C 40,52 60,52 60,40 Z', a: '#120e1a', sw: 2.0 },
    { d: cPath(44, 43, 2.2), a: '#ff981c', sw: 0 },
    { d: cPath(56, 43, 2.2), a: '#ff981c', sw: 0 },
    { d: 'M 34,42 L 20,88 L 80,88 L 66,42 Z', a: '#1a1424', b: '#09060e', sw: 3.0 },
  ],
  cowboy_drifter: [
    { d: 'M 22,34 C 30,22 70,22 78,34 C 65,32 35,32 22,34 Z', a: '#483424', b: '#1e140c', sw: 2.8 },
    { d: 'M 34,32 C 38,20 62,20 66,32 Z', a: '#5a422e', b: '#2a1a10', sw: 2.2 },
    { d: 'M 32,40 L 22,90 L 78,90 L 68,40 Z', a: '#3e2c1e', b: '#18100a', sw: 3.0 },
  ],
  resonator_guitar: [
    { d: 'M 36,32 C 28,42 28,52 34,60 C 26,70 26,84 36,92 C 44,96 56,96 64,92 C 74,84 74,70 66,60 C 72,52 72,42 64,32 Z', a: '#54463a', b: '#241c14', sw: 3.0 },
    { d: cPath(50, 72, 16), a: '#e8edf4', b: '#98a8bc', sw: 2.5 },
    { d: cPath(50, 72, 6), a: '#445060', sw: 1.5 },
    { d: 'M 48,12 L 52,12 L 52,48 L 48,48 Z', a: '#34261a', sw: 2.0 },
  ],
  whiskey_tumbler: [
    { d: 'M 28,24 L 72,24 L 66,86 L 34,86 Z', a: '#e8f0fc', sw: 3.0, alpha: 0.75 },
    { d: 'M 32,44 L 68,44 L 65,82 L 35,82 Z', a: '#ffae2a', b: '#c85a08', sw: 2.0 },
    { d: 'M 36,52 L 52,52 L 50,68 L 38,68 Z', a: '#ffffff', sw: 1.5, alpha: 0.6 },
  ],
  flintlock_pistol: [
    { d: 'M 20,44 L 56,44 L 58,54 L 20,54 Z', a: '#647080', b: '#2c3440', sw: 2.5 },
    { d: 'M 54,46 L 82,68 C 84,76 76,82 70,76 L 52,54 Z', a: '#4a2e18', b: '#201006', sw: 2.8 },
    { d: 'M 40,42 L 40,32 L 46,32 L 46,42 Z', a: '#9aa8b8', sw: 1.8 },
  ],
  devils_wheel: [
    { d: cPath(50, 50, 38), a: '#381216', b: '#160406', sw: 3.5 },
    { d: cPath(50, 50, 30), a: '#ff8a24', b: '#c4180a', sw: 2.5 },
    { d: cPath(50, 50, 8), a: '#ffea64', sw: 2.0 },
    ...Array.from({ length: 8 }, (_, i) => {
      const a = (i * Math.PI * 2) / 8;
      return { d: `M 50,50 L ${(50 + 38 * Math.cos(a)).toFixed(1)},${(50 + 38 * Math.sin(a)).toFixed(1)}`, stroke: '#ffd24a', sw: 2.0, open: true };
    })
  ],
  clock_midnight: [
    { d: cPath(50, 50, 36), a: '#e8d8b4', b: '#9c8454', sw: 3.5 },
    { d: cPath(50, 50, 28), a: '#fffef5', b: '#e8dcc4', sw: 2.0 },
    { d: 'M 50,50 L 50,26', stroke: '#1a1610', sw: 3.0, open: true },
    { d: 'M 50,50 L 50,30', stroke: '#c81c1c', sw: 2.0, open: true },
    { d: cPath(50, 50, 3.5), a: '#1a1610', sw: 0 },
  ],
  silver_dollar: [
    { d: cPath(50, 50, 36), a: '#f4f6fa', b: '#a4b2c4', sw: 3.0 },
    { d: cPath(50, 50, 28), a: '#ffffff', b: '#b8c6d8', sw: 1.8 },
    { d: 'M 40,48 L 50,36 L 60,48 L 56,62 L 44,62 Z', a: '#78889c', sw: 1.5 },
  ],
  galloping_horse: [
    { d: 'M 20,44 C 32,36 64,36 78,48 C 68,54 48,56 34,60 C 26,62 18,52 20,44 Z', a: '#242028', b: '#0e0c12', sw: 3.0 },
    { d: 'M 72,44 C 80,34 88,26 84,18 C 76,22 72,32 70,40 Z', a: '#242028', b: '#0e0c12', sw: 2.5 },
    { d: 'M 32,58 L 14,84 L 18,86 L 38,62 Z', a: '#1c1820', sw: 2.2 },
    { d: 'M 64,52 L 84,78 L 88,76 L 70,50 Z', a: '#1c1820', sw: 2.2 },
  ]
};

export function exportSpriteSvg(name) {
  const shapes = SPRITE_SVG[name];
  if (!shapes) return null;
  const defs = [];
  const body = shapes.map((s, idx) => {
    let fill = 'none';
    if (!s.open && s.a) {
      if (s.b) {
        const id = `g_${name}_${idx}`;
        defs.push(`<radialGradient id="${id}" cx="40%" cy="38%" r="60%"><stop offset="0%" stop-color="${s.a}"/><stop offset="100%" stop-color="${s.b}"/></radialGradient>`);
        fill = `url(#${id})`;
      } else {
        fill = s.a;
      }
    }
    const stroke = s.sw === 0 ? 'none' : (s.stroke || '#12141c');
    const op = s.alpha !== undefined ? ` fill-opacity="${s.alpha}" stroke-opacity="${s.alpha}"` : '';
    return `<path d="${s.d}" fill="${fill}" stroke="${stroke}" stroke-width="${s.sw ?? 2}" stroke-linecap="round" stroke-linejoin="round"${op}/>`;
  });
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="256" height="256">\n  <defs>${defs.join('')}</defs>\n  ${body.join('\n  ')}\n</svg>\n`;
}
"""

SCENES_JS = r"""// Procedural Graphic-Novel & Western Gothic Storyboard Rendering Engine (All 32 Acts)

export function clamp(v, min, max) { return Math.max(min, Math.min(max, v)); }
export function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function roundRectPath(ctx, x, y, w, h, rad) {
  const r = Math.min(rad, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export function drawSpade(ctx, cx, cy, r, color, strokeColor = null, strokeW = 1.5) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(cx, cy - r);
  ctx.bezierCurveTo(cx + r * 0.85, cy - r * 0.35, cx + r * 1.15, cy + r * 0.45, cx, cy + r * 0.65);
  ctx.bezierCurveTo(cx - r * 1.15, cy + r * 0.45, cx - r * 0.85, cy - r * 0.35, cx, cy - r);
  ctx.closePath(); ctx.fill();
  if (strokeColor) { ctx.strokeStyle = strokeColor; ctx.lineWidth = strokeW; ctx.stroke(); }
  ctx.beginPath();
  ctx.moveTo(cx, cy + r * 0.35);
  ctx.quadraticCurveTo(cx, cy + r, cx - r * 0.45, cy + r);
  ctx.lineTo(cx + r * 0.45, cy + r);
  ctx.quadraticCurveTo(cx, cy + r, cx, cy + r * 0.35);
  ctx.closePath(); ctx.fill();
  if (strokeColor) ctx.stroke();
  ctx.restore();
}

export function drawClub(ctx, cx, cy, r, color) {
  ctx.save();
  ctx.fillStyle = color;
  const cr = r * 0.42;
  ctx.beginPath(); ctx.arc(cx, cy - r * 0.36, cr, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(cx - r * 0.42, cy + r * 0.14, cr, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(cx + r * 0.42, cy + r * 0.14, cr, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(cx, cy - r * 0.02, cr * 0.72, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath();
  ctx.moveTo(cx, cy); ctx.quadraticCurveTo(cx, cy + r, cx - r * 0.42, cy + r);
  ctx.lineTo(cx + r * 0.42, cy + r); ctx.quadraticCurveTo(cx, cy + r, cx, cy);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

export function drawDiamond(ctx, cx, cy, r, color) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r * 0.72, cy);
  ctx.lineTo(cx, cy + r); ctx.lineTo(cx - r * 0.72, cy);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

export function drawHeart(ctx, cx, cy, r, color) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(cx, cy + r);
  ctx.bezierCurveTo(cx - r * 1.2, cy + r * 0.35, cx - r * 0.8, cy - r * 0.8, cx, cy - r * 0.3);
  ctx.bezierCurveTo(cx + r * 0.8, cy - r * 0.8, cx + r * 1.2, cy + r * 0.35, cx, cy + r);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

export function drawCard(ctx, cx, cy, w, h, rank, suit, rotDeg = 0, flip = 1, glow = null) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate((rotDeg * Math.PI) / 180);
  ctx.scale(Math.max(0.06, Math.abs(flip)), 1);

  if (glow) { ctx.shadowColor = glow; ctx.shadowBlur = Math.max(12, w * 0.16); }

  const rad = Math.min(14, w * 0.08);
  const x = -w * 0.5, y = -h * 0.5;

  if (flip < 0) {
    roundRectPath(ctx, x, y, w, h, rad);
    const bg = ctx.createLinearGradient(x, y, x + w, y + h);
    bg.addColorStop(0, '#5a121c'); bg.addColorStop(0.5, '#8c1828'); bg.addColorStop(1, '#340a10');
    ctx.fillStyle = bg; ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = '#ffd568'; ctx.lineWidth = Math.max(2, w * 0.03); ctx.stroke();

    ctx.save();
    roundRectPath(ctx, x + w * 0.06, y + h * 0.04, w * 0.88, h * 0.92, rad * 0.7);
    ctx.clip();
    ctx.strokeStyle = 'rgba(255, 215, 120, 0.32)';
    ctx.lineWidth = Math.max(1, w * 0.012);
    const step = Math.max(8, w * 0.12);
    for (let i = -w; i < w + h; i += step) {
      ctx.beginPath(); ctx.moveTo(x + i, y); ctx.lineTo(x + i - h * 0.55, y + h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x + i, y); ctx.lineTo(x + i + h * 0.55, y + h); ctx.stroke();
    }
    ctx.restore();
    drawSpade(ctx, 0, 0, w * 0.18, 'rgba(255, 213, 104, 0.45)');
    ctx.restore();
    return;
  }

  roundRectPath(ctx, x, y, w, h, rad);
  const g = ctx.createLinearGradient(x, y, x, y + h);
  g.addColorStop(0, '#fffcf4'); g.addColorStop(1, '#e6d7b4');
  ctx.fillStyle = g; ctx.fill();
  ctx.shadowBlur = 0;
  ctx.strokeStyle = '#221a14'; ctx.lineWidth = Math.max(2, w * 0.025); ctx.stroke();

  ctx.strokeStyle = 'rgba(150, 118, 76, 0.55)'; ctx.lineWidth = Math.max(1, w * 0.01);
  ctx.strokeRect(x + w * 0.07, y + h * 0.05, w * 0.86, h * 0.90);

  const isRed = suit === 'diamonds' || suit === 'hearts';
  const suitCol = isRed ? '#b81224' : '#141822';
  const drawSuitFn = suit === 'spades' ? drawSpade : (suit === 'clubs' ? drawClub : (suit === 'diamonds' ? drawDiamond : drawHeart));

  ctx.fillStyle = suitCol;
  ctx.font = `bold ${Math.round(h * (rank === 'JOKER' ? 0.085 : 0.15))}px "Rye", Georgia, serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';

  const cornerLabel = rank === 'JOKER' ? '★' : rank;
  ctx.fillText(cornerLabel, x + w * 0.17, y + h * 0.14);
  drawSuitFn(ctx, x + w * 0.17, y + h * 0.27, w * 0.075, suitCol);

  ctx.save();
  ctx.translate(x + w - w * 0.17, y + h - h * 0.14);
  ctx.rotate(Math.PI);
  ctx.fillText(cornerLabel, 0, 0);
  drawSuitFn(ctx, 0, h * 0.13, w * 0.075, suitCol);
  ctx.restore();

  if (rank === 'A' && suit === 'spades') {
    drawSpade(ctx, 0, -h * 0.01, w * 0.30, '#141822', '#e6b840', Math.max(1.5, w * 0.016));
  } else if (rank === 'A' && suit === 'clubs') {
    drawClub(ctx, 0, 0, w * 0.30, '#141822');
    ctx.strokeStyle = '#e6b840'; ctx.lineWidth = Math.max(1.2, w * 0.012);
    ctx.beginPath(); ctx.arc(0, 0, w * 0.26, 0, Math.PI * 2); ctx.stroke();
  } else if (rank === 'A') {
    drawSuitFn(ctx, 0, 0, w * 0.28, suitCol);
  } else if (rank === '8') {
    const spacing = h * 0.155;
    for (let row = -1.5; row <= 1.5; row += 1) {
      drawSuitFn(ctx, -w * 0.18, row * spacing, w * 0.075, suitCol);
      drawSuitFn(ctx, w * 0.18, row * spacing, w * 0.075, suitCol);
    }
  } else if (rank === 'Q') {
    ctx.fillStyle = '#d4a238';
    ctx.beginPath();
    ctx.moveTo(-w * 0.16, -h * 0.15); ctx.lineTo(-w * 0.19, -h * 0.25); ctx.lineTo(-w * 0.07, -h * 0.19);
    ctx.lineTo(0, -h * 0.28); ctx.lineTo(w * 0.07, -h * 0.19); ctx.lineTo(w * 0.19, -h * 0.25); ctx.lineTo(w * 0.16, -h * 0.15);
    ctx.closePath(); ctx.fill();
    drawSuitFn(ctx, 0, h * 0.04, w * 0.25, suitCol);
  } else if (rank === 'JOKER') {
    ctx.fillStyle = '#2e8b1e';
    ctx.beginPath();
    ctx.moveTo(-w * 0.20, -h * 0.08);
    ctx.quadraticCurveTo(-w * 0.25, -h * 0.24, -w * 0.05, -h * 0.14);
    ctx.quadraticCurveTo(0, -h * 0.28, w * 0.05, -h * 0.14);
    ctx.quadraticCurveTo(w * 0.25, -h * 0.24, w * 0.20, -h * 0.08);
    ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#141822'; ctx.beginPath(); ctx.arc(0, h * 0.02, w * 0.16, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#80fa40';
    ctx.beginPath(); ctx.arc(-w * 0.06, -h * 0.01, w * 0.03, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(w * 0.06, -h * 0.01, w * 0.03, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#c8102e';
    ctx.beginPath(); ctx.arc(0, h * 0.04, w * 0.10, 0.15, Math.PI - 0.15); ctx.fill();
    ctx.fillStyle = '#1e6814';
    ctx.font = `bold ${Math.round(h * 0.11)}px "Creepster", Georgia, serif`;
    ctx.fillText('JOKER', 0, h * 0.24);
  } else {
    drawSuitFn(ctx, 0, 0, w * 0.22, suitCol);
  }
  ctx.restore();
}

const MOOD_GRADIENTS = {
  dark_indigo: ['#070410', '#14102b', '#261c46', '#0e0a1a'],
  lunar_blue: ['#050814', '#101c3a', '#1d315c', '#091020'],
  amber_fog: ['#140a04', '#33190a', '#643214', '#1f0e06'],
  warm_amber: ['#180b04', '#3d1c08', '#6b320d', '#1c0c04'],
  dust_explosion: ['#1f0e05', '#4c240c', '#8e4818', '#2a1206'],
  wood_interior: ['#160b06', '#2e180c', '#4a2814', '#180c06'],
  emerald_shadow: ['#04120a', '#0c2b18', '#144225', '#06160c'],
  dutch_noir: ['#080c16', '#141e32', '#23324e', '#0a0e18'],
  crimson_fate: ['#180305', '#3e070e', '#6d0e19', '#1c0306'],
  blood_wax: ['#140204', '#38060b', '#5e0a14', '#160204'],
  venom_green: ['#061204', '#122809', '#224a12', '#081405'],
  metallic_silver: ['#0c1018', '#1e2636', '#38465c', '#10151e'],
  burning_amber: ['#1c0702', '#4c1604', '#8e2d08', '#240a03'],
  trap_locked: ['#12080a', '#2c1016', '#4a1822', '#14080b'],
  comic_split_fire: ['#1a0604', '#4d1408', '#8a280e', '#200804'],
  liminal_storm: ['#0b071c', '#1d1444', '#34226e', '#100a24'],
  ghostly_whispers: ['#10061c', '#261042', '#431a6e', '#140822'],
  eerie_quiet: ['#090c12', '#161e2a', '#263344', '#0b0e14'],
  hellfire_pulse: ['#1a0302', '#520b04', '#9e1c06', '#260502'],
  soul_scale: ['#0d0916', '#221836', '#402c5e', '#120c1c'],
  spark_flash: ['#1c0e04', '#4a2508', '#7d3f0e', '#201005'],
  storm_rupture: ['#070b18', '#142042', '#263a6e', '#090e1c'],
  sonic_resonance: ['#081422', '#142e4c', '#24527e', '#0a1624'],
  flying_timber: ['#1d0c05', '#4c200b', '#7f3812', '#220e05'],
  devil_wraith_lightning: ['#120416', '#320a38', '#5e125a', '#160518'],
  rapid_montage: ['#1c0904', '#47180a', '#7c2b12', '#220a05'],
  golden_supernova: ['#1c0d04', '#5c2c08', '#b86214', '#2e1606'],
  storm_clearing: ['#120e22', '#3a2244', '#8c4438', '#422026'],
  dawn_gallop: ['#180b24', '#5e203a', '#d4582a', '#f7a440'],
  golden_freedom: ['#160a24', '#521a3a', '#c4482a', '#ffdc68'],
};

export function drawAtmosphere(ctx, W, H, t, audio, act) {
  const padX = W * 0.35, padY = H * 0.35;
  const stops = MOOD_GRADIENTS[act.mood] || MOOD_GRADIENTS.dark_indigo;
  const g = ctx.createLinearGradient(0, -padY * 0.3, 0, H + padY * 0.3);
  g.addColorStop(0, stops[0]); g.addColorStop(0.42, stops[1]);
  g.addColorStop(0.78, stops[2]); g.addColorStop(1, stops[3]);
  ctx.fillStyle = g;
  ctx.fillRect(-padX, -padY, W + padX * 2, H + padY * 2);

  const isDawn = act.mood === 'golden_freedom' || act.mood === 'dawn_gallop' || act.mood === 'storm_clearing' || act.mood === 'golden_supernova';
  if (!isDawn) {
    const moonX = W * 0.78, moonY = H * 0.25;
    const mg = ctx.createRadialGradient(moonX, moonY, H * 0.02, moonX, moonY, H * 0.38);
    mg.addColorStop(0, 'rgba(220, 232, 255, 0.20)');
    mg.addColorStop(0.4, 'rgba(140, 170, 220, 0.08)');
    mg.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = mg;
    ctx.fillRect(-padX, -padY, W + padX * 2, H + padY * 2);
  }

  ctx.save();
  ctx.fillStyle = isDawn ? 'rgba(255, 190, 120, 0.10)' : 'rgba(10, 8, 22, 0.28)';
  for (let i = 0; i < 6; i++) {
    const cx = ((i * W * 0.24 + t * (12 + i * 3)) % (W * 1.4)) - W * 0.2;
    const cy = H * (0.16 + (i % 3) * 0.08);
    ctx.beginPath(); ctx.ellipse(cx, cy, W * 0.18, H * 0.065, 0, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();

  const sc = act.scene || '';
  const storm = sc.includes('storm') || sc.includes('thunder') || sc.includes('duel') || sc === 'cold_sweat' || sc === 'solo_ghost_gamblers';
  if (storm) {
    const flash = (Math.sin(t * 11.3) > 0.90 ? 0.32 : 0) + (Math.sin(t * 23.7) > 0.94 ? 0.45 : 0) + audio.beat * 0.14;
    if (flash > 0.08) {
      ctx.fillStyle = `rgba(215, 230, 255, ${Math.min(0.42, flash * 0.55)})`;
      ctx.fillRect(-padX, -padY, W + padX * 2, H + padY * 2);

      ctx.save();
      ctx.strokeStyle = '#ffffff'; ctx.shadowColor = '#80b8ff';
      ctx.shadowBlur = Math.max(12, H * 0.025); ctx.lineWidth = Math.max(2.5, H * 0.005);
      ctx.beginPath();
      let lx = W * (0.25 + 0.5 * ((Math.sin(t * 4.7) + 1) * 0.5)), ly = -H * 0.05;
      ctx.moveTo(lx, ly);
      for (let s = 0; s < 6; s++) {
        lx += Math.sin(s * 5.3 + Math.floor(t * 6)) * W * 0.07;
        ly += H * 0.11;
        ctx.lineTo(lx, ly);
      }
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = 'rgba(180, 210, 255, 0.22)'; ctx.lineWidth = Math.max(1, H * 0.002);
    for (let i = 0; i < 65; i++) {
      const rx = ((i * 173.5 + t * 480) % (W * 1.2)) - W * 0.1;
      const ry = ((i * 97.1 + t * 940) % (H * 1.2)) - H * 0.1;
      ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx - W * 0.008, ry + H * 0.04); ctx.stroke();
    }
    ctx.restore();
  }

  ctx.save();
  const isFire = sc.includes('fire') || sc.includes('hell') || sc.includes('spark') || sc.includes('tallow') || sc.includes('blowout') || sc.includes('curse');
  ctx.fillStyle = isFire ? 'rgba(255, 160, 50, 0.45)' : 'rgba(240, 220, 180, 0.18)';
  for (let i = 0; i < 24; i++) {
    const mx = ((i * 199.3 + Math.sin(t * 0.7 + i) * 60 + t * 18) % W);
    const my = ((i * 131.7 - t * (isFire ? 45 : 15) + H * 10) % H);
    const mr = Math.max(1.2, H * (0.002 + (i % 3) * 0.001));
    ctx.beginPath(); ctx.arc(mx, my, mr, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
}

export function drawBlackCat(ctx, cx, cy, sz, t, pounce = false) {
  ctx.save();
  ctx.translate(cx, cy);
  const sc = sz / 80;
  ctx.scale(sc, sc);

  ctx.fillStyle = '#090a0f'; ctx.strokeStyle = '#25293a'; ctx.lineWidth = 2.5;
  const arch = pounce ? -14 : Math.sin(t * 4) * 4;

  ctx.beginPath(); ctx.moveTo(14, arch + 6); ctx.lineTo(24, 30); ctx.lineTo(32, 30); ctx.lineTo(26, arch + 4); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-22, arch + 6); ctx.lineTo(-26, 30); ctx.lineTo(-18, 30); ctx.lineTo(-12, arch + 6); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.ellipse(0, arch, 34, 17, pounce ? -0.25 : -0.05, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.arc(-28, arch - 12, 14, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-38, arch - 19); ctx.lineTo(-40, arch - 36); ctx.lineTo(-27, arch - 24); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-24, arch - 24); ctx.lineTo(-15, arch - 36); ctx.lineTo(-15, arch - 19); ctx.closePath(); ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#ffde38'; ctx.shadowColor = '#ffb012'; ctx.shadowBlur = 10;
  ctx.beginPath(); ctx.ellipse(-32, arch - 14, 3.2, 4.8, 0.12, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(-22, arch - 14, 3.2, 4.8, -0.12, 0, Math.PI * 2); ctx.fill();
  ctx.shadowBlur = 0; ctx.fillStyle = '#060608';
  ctx.beginPath(); ctx.ellipse(-32, arch - 14, 1.1, 4.2, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(-22, arch - 14, 1.1, 4.2, 0, 0, Math.PI * 2); ctx.fill();

  ctx.strokeStyle = '#090a0f'; ctx.lineWidth = 5; ctx.lineCap = 'round';
  const tailWave = Math.sin(t * 6) * 16;
  ctx.beginPath(); ctx.moveTo(30, arch); ctx.quadraticCurveTo(54, arch - 20, 58 + tailWave, arch - 42); ctx.stroke();
  ctx.restore();
}

export function drawResonatorGuitar(ctx, cx, cy, sz, rotDeg, t, audio) {
  ctx.save();
  ctx.translate(cx, cy); ctx.rotate((rotDeg * Math.PI) / 180);
  const sc = sz / 200; ctx.scale(sc, sc);

  ctx.fillStyle = '#3c2b1e'; ctx.strokeStyle = '#181008'; ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(-34, -36);
  ctx.bezierCurveTo(-55, -18, -55, 12, -40, 32);
  ctx.bezierCurveTo(-70, 52, -70, 86, -45, 110);
  ctx.bezierCurveTo(-20, 125, 20, 125, 45, 110);
  ctx.bezierCurveTo(70, 86, 70, 52, 40, 32);
  ctx.bezierCurveTo(55, 12, 55, -18, 34, -36);
  ctx.closePath(); ctx.fill(); ctx.stroke();

  const chromeG = ctx.createRadialGradient(0, 65, 8, 0, 65, 42);
  chromeG.addColorStop(0, '#ffffff'); chromeG.addColorStop(0.45, '#c8d4e4');
  chromeG.addColorStop(0.85, '#6a788c'); chromeG.addColorStop(1, '#343e4c');
  ctx.fillStyle = chromeG; ctx.beginPath(); ctx.arc(0, 65, 40, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#182028'; ctx.lineWidth = 2.5; ctx.stroke();

  ctx.fillStyle = '#202834'; ctx.beginPath(); ctx.arc(0, 65, 12, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#1c1208'; ctx.fillRect(-6, -125, 12, 92); ctx.fillRect(-10, -142, 20, 22);
  ctx.fillStyle = '#ffd768';
  for (let f = -118; f < -38; f += 8) ctx.fillRect(-6, f, 12, 1.3);

  ctx.strokeStyle = '#e6f0ff'; ctx.lineWidth = 1.2;
  const vibrate = Math.sin(t * 45) * (audio?.beat || 0.3) * 3;
  for (let s = -4; s <= 4; s += 1.6) {
    ctx.beginPath(); ctx.moveTo(s, -125); ctx.lineTo(s + vibrate, 65); ctx.stroke();
  }

  if ((audio?.beat || 0) > 0.25) {
    ctx.save();
    ctx.strokeStyle = '#50d4ff'; ctx.shadowColor = '#8ae6ff'; ctx.shadowBlur = 16; ctx.lineWidth = 3;
    for (let r = 1; r <= 3; r++) {
      ctx.beginPath(); ctx.arc(0, 65, 42 + r * 20 * audio.beat, -0.7, 0.7); ctx.stroke();
      ctx.beginPath(); ctx.arc(0, 65, 42 + r * 20 * audio.beat, Math.PI - 0.7, Math.PI + 0.7); ctx.stroke();
    }
    ctx.restore();
  }
  ctx.restore();
}

export function drawDevilsWheel(ctx, cx, cy, rad, t, shattered = false) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(t * (shattered ? 0.8 : -0.45));

  if (shattered) {
    const pieces = 10;
    for (let i = 0; i < pieces; i++) {
      const ang = (i * Math.PI * 2) / pieces;
      const fly = rad * (0.45 + 0.25 * Math.sin(t * 5 + i));
      ctx.save();
      ctx.translate(Math.cos(ang) * fly, Math.sin(ang) * fly); ctx.rotate(t * 3 + i);
      ctx.fillStyle = i % 2 === 0 ? '#b8141e' : '#181216'; ctx.strokeStyle = '#ffd868'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(rad * 0.45, -rad * 0.16); ctx.lineTo(rad * 0.45, rad * 0.16); ctx.closePath();
      ctx.fill(); ctx.stroke();
      ctx.restore();
    }
    ctx.restore();
    return;
  }

  const rimG = ctx.createRadialGradient(0, 0, rad * 0.68, 0, 0, rad);
  rimG.addColorStop(0, '#5a1216'); rimG.addColorStop(0.7, '#8e1a22'); rimG.addColorStop(1, '#240608');
  ctx.fillStyle = rimG; ctx.beginPath(); ctx.arc(0, 0, rad, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#e6b840'; ctx.lineWidth = Math.max(3, rad * 0.045); ctx.stroke();

  const spokes = 12;
  for (let i = 0; i < spokes; i++) {
    const a0 = (i * Math.PI * 2) / spokes, a1 = ((i + 1) * Math.PI * 2) / spokes;
    ctx.fillStyle = i % 2 === 0 ? '#181216' : '#94141c';
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.arc(0, 0, rad * 0.82, a0, a1); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#ffd868'; ctx.lineWidth = Math.max(1.5, rad * 0.015); ctx.stroke();
  }

  ctx.fillStyle = '#ffcc36'; ctx.beginPath(); ctx.arc(0, 0, rad * 0.20, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#16080a'; ctx.font = `bold ${Math.round(rad * 0.16)}px "Pirata One", serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('XIII', 0, 0);
  ctx.restore();
}

export function drawDrifter(ctx, cx, cy, sz, t, pose = 'idle', audio = { beat: 0.3 }) {
  ctx.save();
  ctx.translate(cx, cy);
  const sc = sz / 220; ctx.scale(sc, sc);

  ctx.fillStyle = '#1e140e'; ctx.strokeStyle = '#0c0604'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.ellipse(0, -68, 52, 12, -0.04, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-24, -68); ctx.lineTo(-19, -98); ctx.lineTo(0, -94); ctx.lineTo(19, -98); ctx.lineTo(24, -68); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#b47c32'; ctx.fillRect(-23, -74, 46, 5);

  ctx.fillStyle = '#6c4932'; ctx.beginPath(); ctx.ellipse(0, -56, 15, 18, 0, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#1a100a'; ctx.fillRect(-16, -66, 32, 11);

  ctx.fillStyle = '#3d291c'; ctx.strokeStyle = '#160d07';
  const billow = Math.sin(t * 3.5) * 14;
  ctx.beginPath(); ctx.moveTo(-24, -44); ctx.lineTo(-50 + billow, 86); ctx.lineTo(46 + billow * 0.5, 86); ctx.lineTo(24, -44); ctx.closePath(); ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#291a10';
  ctx.beginPath(); ctx.moveTo(-18, -44); ctx.lineTo(-6, -14); ctx.lineTo(-24, -22); ctx.closePath(); ctx.fill();
  ctx.beginPath(); ctx.moveTo(18, -44); ctx.lineTo(6, -14); ctx.lineTo(24, -22); ctx.closePath(); ctx.fill();

  ctx.fillStyle = '#160e0a'; ctx.fillRect(-20, 82, 15, 32); ctx.fillRect(5, 82, 15, 32);

  ctx.fillStyle = '#cfd8e4';
  const spurRot = t * 12;
  for (const sx of [-20, 20]) {
    ctx.save(); ctx.translate(sx, 108); ctx.rotate(spurRot);
    ctx.beginPath(); ctx.arc(0, 0, 5, 0, Math.PI * 2); ctx.fill();
    for (let p = 0; p < 5; p++) { const pa = (p * Math.PI * 2) / 5; ctx.fillRect(Math.cos(pa) * 4, Math.sin(pa) * 4, 3, 3); }
    ctx.restore();
  }

  if (pose === 'guitar') {
    drawResonatorGuitar(ctx, 8, 8, 138, -32, t, audio);
    ctx.strokeStyle = '#3d291c'; ctx.lineWidth = 12; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(-24, -36); ctx.lineTo(-32, -8); ctx.lineTo(-8, -6); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(24, -36); ctx.lineTo(30, 8); ctx.lineTo(8, 28); ctx.stroke();
  }
  ctx.restore();
}

export function drawStranger(ctx, cx, cy, sz, t, wraith = false, audio = { beat: 0 }) {
  ctx.save();
  ctx.translate(cx, cy);
  const sc = sz / 240; ctx.scale(sc, sc);

  if (wraith) {
    ctx.save();
    const wg = ctx.createRadialGradient(0, 10, 20, 0, 10, 175);
    wg.addColorStop(0, 'rgba(130, 30, 180, 0.35)'); wg.addColorStop(1, 'rgba(10, 4, 20, 0)');
    ctx.fillStyle = wg; ctx.beginPath(); ctx.arc(0, 10, 175, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = 'rgba(18, 10, 32, 0.90)';
    ctx.beginPath(); ctx.moveTo(0, -60);
    ctx.bezierCurveTo(-150, -105, -185, 45, -105, 145);
    ctx.bezierCurveTo(-40, 105, 40, 105, 105, 145);
    ctx.bezierCurveTo(185, 45, 150, -105, 0, -60); ctx.fill();
    ctx.restore();
  }

  ctx.fillStyle = '#0c0914'; ctx.strokeStyle = '#281e3a'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.ellipse(0, -78, 40, 8, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-19, -78); ctx.lineTo(-16, -138); ctx.lineTo(16, -138); ctx.lineTo(19, -78); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#8e1424'; ctx.fillRect(-18, -86, 36, 7);

  ctx.fillStyle = '#100c1a';
  const floatY = Math.sin(t * 3) * 5;
  ctx.beginPath(); ctx.moveTo(-22, -62); ctx.lineTo(-54, 104 + floatY); ctx.lineTo(54, 104 + floatY); ctx.lineTo(22, -62); ctx.closePath(); ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#ff9820'; ctx.shadowColor = '#ff3c00'; ctx.shadowBlur = 14 + (audio?.beat || 0) * 10;
  ctx.beginPath(); ctx.ellipse(-9, -68, 3.6, 4.6, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(9, -68, 3.6, 4.6, 0, 0, Math.PI * 2); ctx.fill();
  ctx.shadowBlur = 0;
  ctx.restore();
}

export function drawGallopingHorse(ctx, cx, cy, sz, t, withRider = true) {
  ctx.save();
  ctx.translate(cx, cy);
  const sc = sz / 200; ctx.scale(sc, sc);
  ctx.translate(0, Math.sin(t * 14) * 5);

  ctx.fillStyle = '#18110e'; ctx.strokeStyle = '#38261a'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(-58, -12);
  ctx.quadraticCurveTo(-95, -20 + Math.sin(t * 10) * 8, -108, 12);
  ctx.quadraticCurveTo(-82, 6, -56, 2); ctx.closePath(); ctx.fill();

  const legA = Math.sin(t * 14) * 28, legB = Math.cos(t * 14) * 28;
  ctx.lineCap = 'round'; ctx.strokeStyle = '#140e0b'; ctx.lineWidth = 10;
  ctx.beginPath(); ctx.moveTo(-42, 16); ctx.lineTo(-56 + legA, 54); ctx.lineTo(-48 + legA * 0.7, 78); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-34, 16); ctx.lineTo(-22 - legA, 56); ctx.lineTo(-18 - legA * 0.6, 78); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(38, 14); ctx.lineTo(54 + legB, 52); ctx.lineTo(66 + legB * 0.8, 74); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(28, 14); ctx.lineTo(18 - legB, 54); ctx.lineTo(24 - legB * 0.6, 76); ctx.stroke();

  ctx.fillStyle = '#1c1410';
  ctx.beginPath(); ctx.ellipse(0, 0, 58, 25, -0.05, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(38, -8); ctx.lineTo(68, -56); ctx.lineTo(94, -44); ctx.lineTo(86, -30); ctx.lineTo(62, -26); ctx.lineTo(48, 14); ctx.closePath(); ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#4e2e18'; ctx.beginPath(); ctx.ellipse(-4, -22, 22, 8, 0, 0, Math.PI * 2); ctx.fill();
  if (withRider) drawDrifter(ctx, -6, -66, 125, t, 'idle');
  ctx.restore();
}

function drawPokerTableBase(ctx, W, H, feltColor = '#0f4c28') {
  const padX = W * 0.35, padY = H * 0.35;
  ctx.fillStyle = '#22120a';
  ctx.fillRect(-padX, -padY, W + padX * 2, H + padY * 2);

  const railG = ctx.createRadialGradient(W * 0.5, H * 0.52, H * 0.15, W * 0.5, H * 0.52, W * 0.65);
  railG.addColorStop(0, feltColor); railG.addColorStop(0.76, '#082c16');
  railG.addColorStop(0.84, '#4c2b14'); railG.addColorStop(1, '#1e0e06');
  ctx.fillStyle = railG;
  ctx.fillRect(-padX, -padY, W + padX * 2, H + padY * 2);

  const lg = ctx.createRadialGradient(W * 0.5, H * 0.45, H * 0.04, W * 0.5, H * 0.45, W * 0.42);
  lg.addColorStop(0, 'rgba(255, 220, 140, 0.22)'); lg.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = lg;
  ctx.fillRect(-padX, -padY, W + padX * 2, H + padY * 2);
}

function drawCandle(ctx, cx, cy, sz, t, audio) {
  ctx.save();
  ctx.translate(cx, cy);
  const sc = sz / 200; ctx.scale(sc, sc);

  ctx.fillStyle = '#9c7830'; ctx.strokeStyle = '#38280c'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.ellipse(0, 86, 52, 14, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.fillRect(-10, 48, 20, 38);

  const waxG = ctx.createLinearGradient(-22, -45, 22, 50);
  waxG.addColorStop(0, '#c8142a'); waxG.addColorStop(0.6, '#840a18'); waxG.addColorStop(1, '#4a040c');
  ctx.fillStyle = waxG; ctx.fillRect(-20, -35, 40, 85);

  ctx.fillStyle = '#d41830';
  ctx.beginPath(); ctx.ellipse(-15, 4, 5, 24, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(12, 16, 4, 28, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(-4, 28, 5, 16, 0, 0, Math.PI * 2); ctx.fill();

  const flick = Math.sin(t * 14) * 3 + (audio?.beat || 0) * 6;
  const fg = ctx.createRadialGradient(0, -56, 4, 0, -56, 85 + flick * 3);
  fg.addColorStop(0, 'rgba(255, 245, 180, 0.95)'); fg.addColorStop(0.35, 'rgba(255, 130, 30, 0.45)'); fg.addColorStop(1, 'rgba(255, 40, 10, 0)');
  ctx.fillStyle = fg; ctx.beginPath(); ctx.arc(0, -56, 95, 0, Math.PI * 2); ctx.fill();

  ctx.fillStyle = '#ffae24';
  ctx.beginPath(); ctx.moveTo(0, -82 - flick * 0.5); ctx.quadraticCurveTo(16, -54, 0, -40); ctx.quadraticCurveTo(-16, -54, 0, -82 - flick * 0.5); ctx.fill();
  ctx.fillStyle = '#fffce0'; ctx.beginPath(); ctx.ellipse(0, -54, 5, 12, 0, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
}

export function drawStoryScene(ctx, W, H, t, audio, act) {
  const sc = act.scene;
  const cx = W * 0.5, cy = H * 0.5;
  const padX = W * 0.35;

  if (sc === 'storm_crossroads' || sc === 'rider_arrival') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    const hGlow = ctx.createRadialGradient(cx, H * 0.54, H * 0.02, cx, H * 0.54, W * 0.45);
    hGlow.addColorStop(0, 'rgba(135, 165, 235, 0.28)'); hGlow.addColorStop(0.5, 'rgba(70, 85, 145, 0.12)'); hGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = hGlow; ctx.fillRect(-padX, 0, W + padX * 2, H);

    ctx.fillStyle = '#171124';
    ctx.beginPath(); ctx.moveTo(-padX, H * 0.65); ctx.lineTo(W * 0.22, H * 0.51); ctx.lineTo(W * 0.54, H * 0.56);
    ctx.lineTo(W * 0.84, H * 0.49); ctx.lineTo(W + padX, H * 0.62); ctx.lineTo(W + padX, H * 1.3); ctx.lineTo(-padX, H * 1.3); ctx.closePath(); ctx.fill();

    ctx.fillStyle = '#2c2017';
    ctx.beginPath(); ctx.moveTo(cx - W * 0.03, H * 0.56); ctx.lineTo(cx + W * 0.03, H * 0.56); ctx.lineTo(W * 0.90, H * 1.2); ctx.lineTo(W * 0.10, H * 1.2); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#241a12'; ctx.fillRect(-padX, H * 0.68, W + padX * 2, H * 0.08);

    const postX = W * 0.28, postY = H * 0.40, postW = W * 0.012, postH = H * 0.30;
    ctx.fillStyle = '#120d16'; ctx.fillRect(postX, postY, postW, postH);
    ctx.fillStyle = '#3b2618'; ctx.strokeStyle = '#140c06'; ctx.lineWidth = Math.max(2, H * 0.004);
    const signW = W * 0.14, signH = H * 0.042;
    ctx.fillRect(postX - signW * 0.42, postY + H * 0.03, signW, signH);
    ctx.strokeRect(postX - signW * 0.42, postY + H * 0.03, signW, signH);
    ctx.fillStyle = '#f0d8a8'; ctx.font = `bold ${Math.round(H * 0.022)}px "Rye", Georgia, serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('CROSSROADS', postX + signW * 0.08, postY + H * 0.03 + signH * 0.5);

    const lx = postX + signW * 0.45, ly = postY + H * 0.10;
    const lg = ctx.createRadialGradient(lx, ly, H * 0.004, lx, ly, H * 0.08);
    lg.addColorStop(0, '#fff7c4'); lg.addColorStop(0.35, 'rgba(255, 165, 45, 0.65)'); lg.addColorStop(1, 'rgba(255, 100, 10, 0)');
    ctx.fillStyle = lg; ctx.beginPath(); ctx.arc(lx, ly, H * 0.08, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ffdf78'; ctx.beginPath(); ctx.arc(lx, ly, H * 0.011, 0, Math.PI * 2); ctx.fill();

    if (sc === 'rider_arrival') {
      const riderProg = clamp((t - 10.5) / 11, 0, 1);
      drawGallopingHorse(ctx, W * (0.28 + riderProg * 0.30), H * (0.68 - riderProg * 0.02), H * 0.26, t, true);
    }
    ctx.restore();
  } else if (sc === 'black_cat_stalk' || sc === 'black_cat_cross') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = 'rgba(220, 236, 255, 0.85)'; ctx.beginPath(); ctx.arc(W * 0.78, H * 0.26, H * 0.09, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#101c3a'; ctx.beginPath(); ctx.arc(W * 0.755, H * 0.245, H * 0.08, 0, Math.PI * 2); ctx.fill();

    ctx.fillStyle = '#18120e'; ctx.fillRect(-padX, H * 0.64, W + padX * 2, H * 0.5);
    ctx.strokeStyle = '#322419'; ctx.lineWidth = Math.max(3, H * 0.008);
    for (let x = 0; x <= W; x += W * 0.14) { ctx.beginPath(); ctx.moveTo(x, H * 0.55); ctx.lineTo(x, H * 0.67); ctx.stroke(); }
    ctx.beginPath(); ctx.moveTo(-padX, H * 0.58); ctx.lineTo(W + padX, H * 0.58); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(-padX, H * 0.62); ctx.lineTo(W + padX, H * 0.62); ctx.stroke();

    const catProg = clamp((t - (sc === 'black_cat_stalk' ? 21.5 : 30.89)) / 8, 0, 1);
    const catX = W * (0.18 + catProg * 0.64), catY = H * 0.71;
    ctx.fillStyle = 'rgba(6, 5, 10, 0.55)'; ctx.beginPath(); ctx.ellipse(catX + W * 0.03, catY + H * 0.06, W * 0.06, H * 0.02, 0, 0, Math.PI * 2); ctx.fill();
    drawBlackCat(ctx, catX, catY, H * 0.22, t, sc === 'black_cat_cross');
    ctx.restore();
  } else if (sc === 'smoke_curls') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    const glow = ctx.createRadialGradient(cx, H * 0.78, H * 0.02, cx, H * 0.78, H * 0.42);
    glow.addColorStop(0, 'rgba(255, 150, 35, 0.85)'); glow.addColorStop(0.45, 'rgba(200, 60, 10, 0.32)'); glow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = glow; ctx.fillRect(-padX, 0, W + padX * 2, H);
    ctx.fillStyle = '#1c0f08'; ctx.fillRect(cx - W * 0.12, H * 0.74, W * 0.24, H * 0.05);

    for (let p = 0; p < 5; p++) {
      ctx.strokeStyle = `rgba(220, 200, 175, ${0.26 - p * 0.04})`;
      ctx.lineWidth = H * (0.045 - p * 0.006); ctx.lineCap = 'round';
      ctx.beginPath();
      const baseX = cx + (p - 2) * W * 0.04; ctx.moveTo(baseX, H * 0.74);
      for (let s = 1; s <= 6; s++) ctx.lineTo(baseX + Math.sin(t * 2.2 + s * 1.1 + p) * W * 0.065, H * (0.74 - s * 0.095));
      ctx.stroke();
    }
    drawDrifter(ctx, W * 0.26, H * 0.64, H * 0.34, t, 'idle');
    ctx.restore();
  } else if (sc === 'whiskey_bar') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#26140a'; ctx.fillRect(W * 0.14, H * 0.14, W * 0.72, H * 0.46);
    ctx.strokeStyle = '#6c4420'; ctx.lineWidth = Math.max(3, H * 0.008); ctx.strokeRect(W * 0.14, H * 0.14, W * 0.72, H * 0.46);
    for (let i = 0; i < 7; i++) {
      const bx = W * (0.20 + i * 0.10);
      ctx.fillStyle = i % 2 === 0 ? '#5c2408' : '#2a4a18';
      ctx.fillRect(bx - W * 0.014, H * 0.34, W * 0.028, H * 0.14);
      ctx.fillRect(bx - W * 0.006, H * 0.29, W * 0.012, H * 0.05);
    }

    ctx.fillStyle = '#3c2414'; ctx.fillRect(-padX, H * 0.62, W + padX * 2, H * 0.5);
    ctx.fillStyle = '#5c361d'; ctx.fillRect(-padX, H * 0.59, W + padX * 2, H * 0.045);

    const tw = H * 0.24, th = H * 0.28, bx = cx, by = H * 0.53;
    const gTumbler = ctx.createLinearGradient(bx - tw * 0.5, by - th * 0.5, bx + tw * 0.5, by + th * 0.5);
    gTumbler.addColorStop(0, 'rgba(240, 248, 255, 0.75)'); gTumbler.addColorStop(0.5, 'rgba(180, 210, 240, 0.22)'); gTumbler.addColorStop(1, 'rgba(240, 248, 255, 0.65)');
    ctx.fillStyle = gTumbler;
    ctx.beginPath(); ctx.moveTo(bx - tw * 0.5, by - th * 0.5); ctx.lineTo(bx + tw * 0.5, by - th * 0.5);
    ctx.lineTo(bx + tw * 0.4, by + th * 0.5); ctx.lineTo(bx - tw * 0.4, by + th * 0.5); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = Math.max(2, H * 0.005); ctx.stroke();

    const liqG = ctx.createLinearGradient(bx, by - th * 0.1, bx, by + th * 0.48);
    liqG.addColorStop(0, '#ffb430'); liqG.addColorStop(0.7, '#c85a08'); liqG.addColorStop(1, '#662402');
    ctx.fillStyle = liqG;
    ctx.beginPath();
    ctx.moveTo(bx - tw * 0.45, by - th * 0.08 + Math.sin(t * 5) * th * 0.04);
    ctx.lineTo(bx + tw * 0.45, by - th * 0.08 - Math.sin(t * 5) * th * 0.04);
    ctx.lineTo(bx + tw * 0.38, by + th * 0.47); ctx.lineTo(bx - tw * 0.38, by + th * 0.47); ctx.closePath(); ctx.fill();

    ctx.strokeStyle = 'rgba(255, 240, 180, 0.75)'; ctx.lineWidth = Math.max(2, H * 0.004);
    for (let c = 0; c < 3; c++) {
      ctx.beginPath(); ctx.ellipse(bx, by + th * 0.16, tw * (0.28 - c * 0.06), th * (0.07 - c * 0.015), t * 2 + c, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.restore();
  } else if (sc === 'boots_saloon_door') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#382212'; ctx.fillRect(-padX, H * 0.54, W + padX * 2, H * 0.6);
    ctx.strokeStyle = '#180d05'; ctx.lineWidth = Math.max(2, H * 0.004);
    for (let i = -4; i <= 14; i++) { ctx.beginPath(); ctx.moveTo(cx + (i - 5) * W * 0.05, H * 0.54); ctx.lineTo(cx + (i - 5) * W * 0.13, H * 1.1); ctx.stroke(); }

    const doorOpen = clamp((t - 46.07) * 1.8, 0.15, 1.0);
    const beamG = ctx.createLinearGradient(cx, H * 0.14, cx, H * 0.85);
    beamG.addColorStop(0, 'rgba(255, 195, 110, 0.55)'); beamG.addColorStop(1, 'rgba(255, 140, 50, 0)');
    ctx.fillStyle = beamG;
    ctx.beginPath(); ctx.moveTo(cx - W * 0.18, H * 0.14); ctx.lineTo(cx + W * 0.18, H * 0.14); ctx.lineTo(cx + W * 0.34, H * 0.86); ctx.lineTo(cx - W * 0.34, H * 0.86); ctx.closePath(); ctx.fill();

    ctx.fillStyle = '#5c361a'; ctx.strokeStyle = '#1e1005'; ctx.lineWidth = Math.max(3, H * 0.006);
    const dw = W * 0.17 * (1 - doorOpen * 0.55), dh = H * 0.42;
    ctx.fillRect(cx - W * 0.18, H * 0.18, dw, dh); ctx.strokeRect(cx - W * 0.18, H * 0.18, dw, dh);
    ctx.fillRect(cx + W * 0.18 - dw, H * 0.18, dw, dh); ctx.strokeRect(cx + W * 0.18 - dw, H * 0.18, dw, dh);

    drawDrifter(ctx, cx, H * 0.56, H * 0.44, t, 'idle');
    ctx.restore();
  } else if (sc === 'spurs_scraping') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#3a2314'; ctx.fillRect(-padX, H * 0.52, W + padX * 2, H * 0.6);
    ctx.strokeStyle = '#1a0e06'; ctx.lineWidth = Math.max(2, H * 0.005);
    for (let y = H * 0.58; y < H * 1.1; y += H * 0.09) { ctx.beginPath(); ctx.moveTo(-padX, y); ctx.lineTo(W + padX, y); ctx.stroke(); }

    const bx = W * (0.45 + Math.sin(t * 2) * 0.04), by = H * 0.58;
    ctx.fillStyle = '#1e110a'; ctx.strokeStyle = '#4a2e1a'; ctx.lineWidth = Math.max(3, H * 0.006);
    ctx.beginPath(); ctx.moveTo(bx - W * 0.07, H * 0.12); ctx.lineTo(bx + W * 0.05, H * 0.12);
    ctx.lineTo(bx + W * 0.07, by + H * 0.06); ctx.lineTo(bx + W * 0.22, by + H * 0.10);
    ctx.lineTo(bx + W * 0.22, by + H * 0.16); ctx.lineTo(bx - W * 0.08, by + H * 0.16); ctx.closePath(); ctx.fill(); ctx.stroke();

    const sx = bx - W * 0.085, sy = by + H * 0.10;
    ctx.save(); ctx.translate(sx, sy); ctx.rotate(t * 8); ctx.fillStyle = '#dce6f2';
    const sr = H * 0.055;
    for (let p = 0; p < 7; p++) { ctx.rotate((Math.PI * 2) / 7); ctx.beginPath(); ctx.moveTo(0, -sr * 0.22); ctx.lineTo(sr, 0); ctx.lineTo(0, sr * 0.22); ctx.closePath(); ctx.fill(); }
    ctx.restore();

    ctx.fillStyle = '#ffbe38';
    for (let k = 0; k < 8; k++) {
      ctx.beginPath(); ctx.arc(sx - W * (0.03 + k * 0.025), sy + H * 0.04 - Math.abs(Math.sin(t * 9 + k)) * H * 0.08, H * 0.007, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  } else if (sc === 'stranger_shuffles') {
    drawPokerTableBase(ctx, W, H, '#0c3f20');
    ctx.save();
    drawStranger(ctx, cx, H * 0.34, H * 0.38, t, false, audio);
    const nCards = 9, cw = W * 0.075, ch = cw * 1.42;
    for (let i = 0; i < nCards; i++) {
      const f = i / (nCards - 1) - 0.5;
      drawCard(ctx, cx + f * W * 0.38, H * 0.62 - Math.cos(f * Math.PI) * H * 0.14 + Math.sin(t * 8 + i) * H * 0.02, cw, ch, 'A', 'spades', f * 42, -1, '#1c6e40');
    }
    ctx.restore();
  } else if (sc === 'cold_sweat') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#120d0a';
    ctx.beginPath(); ctx.moveTo(W * 0.18, H * 1.1); ctx.quadraticCurveTo(cx, H * 0.66, W * 0.82, H * 1.1); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#744f38'; ctx.fillRect(cx - W * 0.07, H * 0.45, W * 0.14, H * 0.32);
    ctx.beginPath(); ctx.ellipse(cx, H * 0.44, W * 0.13, H * 0.18, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#1a110b';
    ctx.beginPath(); ctx.ellipse(cx, H * 0.31, W * 0.38, H * 0.07, -0.06, 0, Math.PI * 2); ctx.fill();
    ctx.fillRect(cx - W * 0.14, H * 0.10, W * 0.28, H * 0.20);
    ctx.fillStyle = '#dceaff';
    ctx.beginPath(); ctx.ellipse(cx - W * 0.05, H * 0.41, W * 0.022, H * 0.011, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx + W * 0.05, H * 0.41, W * 0.022, H * 0.011, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#142038';
    ctx.beginPath(); ctx.arc(cx - W * 0.05, H * 0.41, H * 0.011, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(cx + W * 0.05, H * 0.41, H * 0.011, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = 'rgba(180, 225, 255, 0.88)';
    for (let d = 0; d < 4; d++) {
      ctx.beginPath(); ctx.ellipse(cx + (d % 2 === 0 ? -1 : 1) * W * (0.08 + d * 0.01), H * (0.38 + ((t * 0.18 + d * 0.23) % 0.35)), W * 0.006, H * 0.016, 0, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  } else if (sc === 'deal_dead_mans_hand' || sc === 'ante_up_cut' || sc === 'final_card_thunder') {
    drawPokerTableBase(ctx, W, H, sc === 'final_card_thunder' ? '#0d3622' : '#10522a');
    if (sc === 'final_card_thunder') {
      ctx.fillStyle = `rgba(190, 220, 255, ${0.18 * audio.beat})`;
      ctx.fillRect(-padX, -H * 0.3, W + padX * 2, H * 1.6);
    }
    ctx.save();
    const cardW = W * 0.11, cardH = cardW * 1.45;
    drawCard(ctx, cx - cardW * 1.85, cy, cardW, cardH, 'A', 'spades', -10, 1, '#58b8ff');
    drawCard(ctx, cx - cardW * 0.92, cy - H * 0.02, cardW, cardH, '8', 'spades', -4, 1, '#58b8ff');
    drawCard(ctx, cx, cy - H * 0.03, cardW, cardH, 'A', 'clubs', 0, 1, '#58b8ff');
    drawCard(ctx, cx + cardW * 0.92, cy - H * 0.02, cardW, cardH, '8', 'clubs', 4, 1, '#58b8ff');
    const riverFlip = sc === 'final_card_thunder' ? Math.cos(clamp((t - 160.28) * 1.5, 0, 1) * Math.PI) * -1 : (sc === 'ante_up_cut' ? -1 : 1);
    drawCard(ctx, cx + cardW * 1.85, cy, cardW, cardH, 'Q', 'diamonds', 10, riverFlip || 0.2, '#ff3850');
    ctx.restore();
  } else if (sc === 'joker_sleeve') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#0e0a16'; ctx.strokeStyle = '#3c2a50'; ctx.lineWidth = Math.max(2, H * 0.005);
    ctx.beginPath(); ctx.moveTo(-padX, H * 0.34); ctx.lineTo(W * 0.44, H * 0.44); ctx.lineTo(W * 0.40, H * 0.68); ctx.lineTo(-padX, H * 0.64); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#d8d0c4'; ctx.beginPath(); ctx.ellipse(W * 0.48, H * 0.56, W * 0.06, H * 0.04, 0.2, 0, Math.PI * 2); ctx.fill();
    const cardW = W * 0.18, cardH = cardW * 1.44;
    drawCard(ctx, W * 0.56 + Math.sin(t * 2.5) * W * 0.02, H * 0.48, cardW, cardH, 'JOKER', 'spades', 14, 1, '#70ff38');
    ctx.restore();
  } else if (sc === 'silver_dollars') {
    drawPokerTableBase(ctx, W, H, '#0f4725');
    ctx.save();
    const stacks = [
      { x: cx - W * 0.20, count: 7, y: H * 0.64 }, { x: cx - W * 0.07, count: 11, y: H * 0.66 },
      { x: cx + W * 0.07, count: 9, y: H * 0.63 }, { x: cx + W * 0.20, count: 5, y: H * 0.67 },
    ];
    const rx = W * 0.055, ry = H * 0.024;
    for (const st of stacks) {
      for (let c = 0; c < st.count; c++) {
        const cyCoin = st.y - c * H * 0.030;
        const cg = ctx.createLinearGradient(st.x - rx, cyCoin, st.x + rx, cyCoin);
        cg.addColorStop(0, '#78889a'); cg.addColorStop(0.35, '#f2f6fc'); cg.addColorStop(0.7, '#b0becd'); cg.addColorStop(1, '#586675');
        ctx.fillStyle = cg; ctx.strokeStyle = '#28323e'; ctx.lineWidth = Math.max(1.5, H * 0.003);
        ctx.beginPath(); ctx.ellipse(st.x, cyCoin + H * 0.014, rx, ry, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.beginPath(); ctx.ellipse(st.x, cyCoin, rx, ry, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
    }
    ctx.restore();
  } else if (sc === 'lamplight_eye') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#0c0604'; ctx.fillRect(-padX, -H * 0.3, W + padX * 2, H * 1.6);
    ctx.beginPath(); ctx.moveTo(W * 0.14, cy); ctx.quadraticCurveTo(cx, H * 0.22, W * 0.86, cy); ctx.quadraticCurveTo(cx, H * 0.78, W * 0.14, cy); ctx.closePath();
    ctx.fillStyle = '#e8d8c0'; ctx.fill(); ctx.strokeStyle = '#7a3c14'; ctx.lineWidth = Math.max(4, H * 0.01); ctx.stroke();
    ctx.save(); ctx.clip();
    const ir = H * 0.17;
    const ig = ctx.createRadialGradient(cx, cy, ir * 0.18, cx, cy, ir);
    ig.addColorStop(0, '#ffea70'); ig.addColorStop(0.45, '#d85c10'); ig.addColorStop(0.85, '#4c1404'); ig.addColorStop(1, '#1a0602');
    ctx.fillStyle = ig; ctx.beginPath(); ctx.arc(cx, cy, ir, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#080404'; ctx.beginPath(); ctx.arc(cx, cy, ir * 0.42, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fff8c8'; ctx.beginPath(); ctx.ellipse(cx - ir * 0.18, cy - ir * 0.15 + Math.sin(t * 11) * H * 0.008, ir * 0.12, ir * 0.20, 0, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    ctx.restore();
  } else if (sc === 'chorus_showdown_1' || sc === 'chorus_saloon_blowout' || sc === 'final_chorus_break_curse') {
    const panelW = W / 3;
    const isBlowout = sc === 'chorus_saloon_blowout';
    const isCurseBreak = sc === 'final_chorus_break_curse';

    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, panelW, H); ctx.clip();
    drawAtmosphere(ctx, panelW, H, t, audio, { mood: isCurseBreak ? 'golden_supernova' : 'warm_amber', scene: 'showdown' });
    drawDrifter(ctx, panelW * 0.5, H * 0.50, H * 0.42, t, isCurseBreak ? 'guitar' : 'idle', audio);
    ctx.restore();

    ctx.save(); ctx.beginPath(); ctx.rect(panelW, 0, panelW, H); ctx.clip(); ctx.translate(panelW, 0);
    drawAtmosphere(ctx, panelW, H, t, audio, { mood: isCurseBreak ? 'golden_freedom' : 'crimson_fate', scene: 'showdown' });
    const cardW = panelW * 0.34, cardH = cardW * 1.44;
    drawCard(ctx, panelW * 0.34, H * 0.44, cardW, cardH, 'A', 'spades', -10, 1, isCurseBreak ? '#ffd248' : '#ff3848');
    drawCard(ctx, panelW * 0.66, H * 0.44, cardW, cardH, '8', 'spades', 10, 1, isCurseBreak ? '#ffd248' : '#ff3848');
    if (isBlowout) {
      ctx.fillStyle = '#5c3418';
      for (let b = 0; b < 6; b++) {
        ctx.save(); ctx.translate(panelW * (0.2 + b * 0.12), H * (0.25 + (b % 3) * 0.2)); ctx.rotate(t * 4 + b);
        ctx.fillRect(-panelW * 0.08, -H * 0.015, panelW * 0.16, H * 0.03); ctx.restore();
      }
    }
    ctx.restore();

    ctx.save(); ctx.beginPath(); ctx.rect(panelW * 2, 0, panelW, H); ctx.clip(); ctx.translate(panelW * 2, 0);
    drawAtmosphere(ctx, panelW, H, t, audio, { mood: isCurseBreak ? 'devil_wraith_lightning' : 'dark_indigo', scene: 'showdown_duel' });
    drawStranger(ctx, panelW * 0.5, H * 0.50, H * 0.44, t, isCurseBreak || isBlowout, audio);
    ctx.restore();

    ctx.save();
    ctx.strokeStyle = '#0e0b12'; ctx.lineWidth = Math.max(4, W * 0.006);
    ctx.beginPath(); ctx.moveTo(panelW, 0); ctx.lineTo(panelW, H); ctx.moveTo(panelW * 2, 0); ctx.lineTo(panelW * 2, H); ctx.stroke();
    ctx.strokeStyle = '#d4a240'; ctx.lineWidth = Math.max(1.5, W * 0.002); ctx.stroke();
    ctx.restore();
  } else if (sc === 'solo_ghost_gamblers') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    for (const wx of [W * 0.22, W * 0.50, W * 0.78]) {
      ctx.fillStyle = 'rgba(130, 175, 255, 0.16)';
      ctx.beginPath(); ctx.arc(wx, H * 0.30, W * 0.06, Math.PI, 0); ctx.lineTo(wx + W * 0.06, H * 0.52); ctx.lineTo(wx - W * 0.06, H * 0.52); ctx.closePath(); ctx.fill();
    }
    ctx.fillStyle = 'rgba(20, 68, 52, 0.75)'; ctx.strokeStyle = '#5c3c24'; ctx.lineWidth = Math.max(4, H * 0.01);
    ctx.beginPath(); ctx.ellipse(cx, H * 0.70, W * 0.28, H * 0.12, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    ctx.globalAlpha = 0.65;
    drawDrifter(ctx, W * 0.24, H * 0.54, H * 0.36, t, 'guitar', audio);
    drawStranger(ctx, W * 0.76, H * 0.52, H * 0.38, t, true, audio);
    ctx.globalAlpha = 1.0;

    const cw = W * 0.07, ch = cw * 1.44;
    drawCard(ctx, cx - W * 0.06, H * 0.58 + Math.sin(t * 3) * H * 0.02, cw, ch, 'A', 'spades', -14, 1, '#84beff');
    drawCard(ctx, cx + W * 0.06, H * 0.58 - Math.sin(t * 3) * H * 0.02, cw, ch, '8', 'clubs', 14, 1, '#c270f8');
    ctx.restore();
  } else if (sc === 'crimson_tallow') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#20100a'; ctx.fillRect(-padX, H * 0.68, W + padX * 2, H * 0.4);
    drawCandle(ctx, cx, H * 0.52, H * 0.44, t, audio);
    drawCard(ctx, cx - W * 0.22, H * 0.66, W * 0.10, W * 0.144, 'A', 'spades', -22, 1, '#ff3840');
    drawCard(ctx, cx + W * 0.22, H * 0.66, W * 0.10, W * 0.144, '8', 'spades', 18, 1, '#ff3840');
    ctx.restore();
  } else if (sc === 'bleeding_queen') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    const cw = W * 0.18, ch = cw * 1.45;
    drawCard(ctx, cx, H * 0.46, cw, ch, 'Q', 'diamonds', -6, 1, '#ff2644');
    ctx.fillStyle = '#d41432';
    for (let d = 0; d < 4; d++) {
      const dx = cx + (d - 1.5) * cw * 0.14, len = H * (0.08 + ((t * 0.25 + d * 0.3) % 0.18));
      roundRectPath(ctx, dx - cw * 0.02, H * 0.52, cw * 0.04, len, Math.max(2, cw * 0.02));
      ctx.fill();
    }
    ctx.restore();
  } else if (sc === 'cat_on_keg') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#26150b'; ctx.fillRect(-padX, H * 0.72, W + padX * 2, H * 0.4);
    const kw = W * 0.18, kh = H * 0.32, kx = cx, ky = H * 0.62;
    ctx.fillStyle = '#4e2b14'; ctx.strokeStyle = '#1a0c04'; ctx.lineWidth = Math.max(3, H * 0.006);
    ctx.beginPath(); ctx.ellipse(kx, ky, kw * 0.5, kh * 0.5, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.strokeStyle = '#5a6672'; ctx.lineWidth = Math.max(4, H * 0.01);
    ctx.beginPath(); ctx.moveTo(kx - kw * 0.46, ky - kh * 0.22); ctx.lineTo(kx + kw * 0.46, ky - kh * 0.22); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(kx - kw * 0.46, ky + kh * 0.22); ctx.lineTo(kx + kw * 0.46, ky + kh * 0.22); ctx.stroke();
    drawBlackCat(ctx, kx, ky - kh * 0.52 - Math.abs(Math.sin(t * 3.2)) * H * 0.04, H * 0.22, t, true);
    ctx.restore();
  } else if (sc === 'midnight_bell') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    for (let r = 1; r <= 3; r++) {
      ctx.strokeStyle = `rgba(255, 90, 30, ${0.45 - r * 0.10})`; ctx.lineWidth = Math.max(2, H * 0.006);
      ctx.beginPath(); ctx.arc(cx, H * 0.45, H * (0.18 + r * 0.09 + audio.beat * 0.04), 0, Math.PI * 2); ctx.stroke();
    }
    const cr = H * 0.21;
    ctx.fillStyle = '#24180c'; ctx.strokeStyle = '#d4a644'; ctx.lineWidth = Math.max(5, H * 0.012);
    ctx.beginPath(); ctx.arc(cx, H * 0.45, cr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#fff5dc'; ctx.beginPath(); ctx.arc(cx, H * 0.45, cr * 0.85, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#181008'; ctx.font = `bold ${Math.round(cr * 0.22)}px "Cinzel Decorative", Georgia, serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('XII', cx, H * 0.45 - cr * 0.62); ctx.fillText('VI', cx, H * 0.45 + cr * 0.62);
    ctx.strokeStyle = '#181008'; ctx.lineWidth = Math.max(4, H * 0.008);
    ctx.beginPath(); ctx.moveTo(cx, H * 0.45); ctx.lineTo(cx, H * 0.45 - cr * 0.56); ctx.stroke();
    ctx.strokeStyle = '#c81420'; ctx.lineWidth = Math.max(2.5, H * 0.005);
    ctx.beginPath(); ctx.moveTo(cx, H * 0.45); ctx.lineTo(cx, H * 0.45 - cr * 0.72); ctx.stroke();
    ctx.restore();
  } else if (sc === 'gold_chip_scales') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    const tilt = Math.sin(t * 2.2) * 0.14;
    ctx.strokeStyle = '#d4a23a'; ctx.lineWidth = Math.max(5, H * 0.012);
    ctx.beginPath(); ctx.moveTo(cx, H * 0.24); ctx.lineTo(cx, H * 0.72); ctx.stroke();
    ctx.fillStyle = '#b48224'; ctx.fillRect(cx - W * 0.10, H * 0.71, W * 0.20, H * 0.03);

    const beamW = W * 0.24;
    const lx = cx - Math.cos(tilt) * beamW, ly = H * 0.30 - Math.sin(tilt) * beamW;
    const rx = cx + Math.cos(tilt) * beamW, ry = H * 0.30 + Math.sin(tilt) * beamW;
    ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(rx, ry); ctx.stroke();

    ctx.lineWidth = Math.max(2, H * 0.004);
    ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx - W * 0.06, ly + H * 0.22); ctx.moveTo(lx, ly); ctx.lineTo(lx + W * 0.06, ly + H * 0.22); ctx.stroke();
    ctx.fillStyle = '#c4922c'; ctx.beginPath(); ctx.ellipse(lx, ly + H * 0.22, W * 0.075, H * 0.025, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ffda48'; ctx.beginPath(); ctx.ellipse(lx, ly + H * 0.19, W * 0.042, H * 0.018, 0, 0, Math.PI * 2); ctx.fill();

    ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx - W * 0.06, ry + H * 0.22); ctx.moveTo(rx, ry); ctx.lineTo(rx + W * 0.06, ry + H * 0.22); ctx.stroke();
    ctx.fillStyle = '#c4922c'; ctx.beginPath(); ctx.ellipse(rx, ry + H * 0.22, W * 0.075, H * 0.025, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#b458ff'; ctx.shadowColor = '#d28eff'; ctx.shadowBlur = 20;
    ctx.beginPath(); ctx.arc(rx, ry + H * 0.16, H * 0.045, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
    ctx.restore();
  } else if (sc === 'flintlock_spark') {
    drawPokerTableBase(ctx, W, H, '#0f3820');
    ctx.save();
    const cw = W * 0.10, ch = cw * 1.44;
    drawCard(ctx, cx - W * 0.14, H * 0.62, cw, ch, 'A', 'clubs', -18, 1);
    drawCard(ctx, cx + W * 0.14, H * 0.64, cw, ch, '8', 'clubs', 16, 1);

    ctx.fillStyle = '#4e5c6b'; ctx.strokeStyle = '#181e24'; ctx.lineWidth = Math.max(3, H * 0.006);
    ctx.fillRect(cx - W * 0.22, H * 0.30, W * 0.26, H * 0.055);
    ctx.fillStyle = '#4c2c16';
    ctx.beginPath(); ctx.moveTo(cx + W * 0.02, H * 0.30); ctx.lineTo(cx + W * 0.18, H * 0.48);
    ctx.lineTo(cx + W * 0.13, H * 0.54); ctx.lineTo(cx - W * 0.01, H * 0.355); ctx.closePath(); ctx.fill(); ctx.stroke();

    const spX = cx - W * 0.04, spY = H * 0.28;
    const sg = ctx.createRadialGradient(spX, spY, 2, spX, spY, H * 0.16);
    sg.addColorStop(0, '#ffffff'); sg.addColorStop(0.3, '#ffbe32'); sg.addColorStop(1, 'rgba(255, 80, 10, 0)');
    ctx.fillStyle = sg; ctx.beginPath(); ctx.arc(spX, spY, H * 0.16, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#ffe068'; ctx.lineWidth = Math.max(2, H * 0.004);
    for (let i = 0; i < 12; i++) {
      const a = (i * Math.PI * 2) / 12 + t * 2, len = H * (0.06 + (i % 3) * 0.04);
      ctx.beginPath(); ctx.moveTo(spX, spY); ctx.lineTo(spX + Math.cos(a) * len, spY + Math.sin(a) * len); ctx.stroke();
    }
    ctx.restore();
  } else if (sc === 'six_strings_shatter_wheel' || sc === 'solo_cosmic_duel') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    drawDevilsWheel(ctx, W * 0.72, H * 0.42, H * 0.25, t, sc === 'six_strings_shatter_wheel' && t > 171.88);
    drawStranger(ctx, W * 0.72, H * 0.56, H * 0.40, t, true, audio);
    drawDrifter(ctx, W * 0.26, H * 0.58, H * 0.40, t, 'guitar', audio);
    ctx.strokeStyle = '#5cd6ff'; ctx.shadowColor = '#8ae8ff'; ctx.shadowBlur = 20; ctx.lineWidth = Math.max(3, H * 0.006);
    ctx.beginPath(); ctx.moveTo(W * 0.34, H * 0.52); ctx.quadraticCurveTo(cx, H * 0.34 + Math.sin(t * 20) * H * 0.06, W * 0.65, H * 0.44); ctx.stroke();
    ctx.restore();
  } else if (sc === 'bridge_cards_hit_wood') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    ctx.fillStyle = '#3c2111'; ctx.fillRect(-padX, H * 0.20, W + padX * 2, H);
    ctx.strokeStyle = '#1c0d05'; ctx.lineWidth = Math.max(2, H * 0.005);
    for (let y = H * 0.25; y < H; y += H * 0.12) { ctx.beginPath(); ctx.moveTo(-padX, y); ctx.lineTo(W + padX, y); ctx.stroke(); }
    ctx.strokeStyle = `rgba(255, 200, 90, ${0.3 + audio.beat * 0.5})`; ctx.lineWidth = Math.max(3, H * 0.007);
    ctx.beginPath(); ctx.ellipse(cx, cy, W * (0.20 + audio.beat * 0.10), H * (0.12 + audio.beat * 0.06), 0, 0, Math.PI * 2); ctx.stroke();

    const cw = W * 0.12, ch = cw * 1.44;
    drawCard(ctx, cx - W * 0.16, H * 0.48, cw, ch, 'A', 'spades', -18 + Math.sin(t * 7) * 4, 1, '#ffb838');
    drawCard(ctx, cx, H * 0.46, cw, ch, '8', 'spades', 4, 1, '#ff3848');
    drawCard(ctx, cx + W * 0.16, H * 0.48, cw, ch, 'A', 'clubs', 16 - Math.sin(t * 7) * 4, 1, '#ffb838');
    ctx.restore();
  } else if (sc === 'dawn_aftermath') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    const sunG = ctx.createRadialGradient(cx, H * 0.62, H * 0.02, cx, H * 0.62, H * 0.48);
    sunG.addColorStop(0, '#ffe89c'); sunG.addColorStop(0.35, 'rgba(240, 120, 50, 0.55)'); sunG.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = sunG; ctx.fillRect(-padX, 0, W + padX * 2, H);
    ctx.fillStyle = '#1c100c'; ctx.fillRect(-padX, H * 0.64, W + padX * 2, H * 0.5);
    ctx.fillStyle = '#120a08'; ctx.fillRect(W * 0.24, H * 0.44, W * 0.012, H * 0.22); ctx.fillRect(W * 0.20, H * 0.47, W * 0.09, H * 0.03);
    drawDrifter(ctx, cx, H * 0.58, H * 0.34, t, 'idle');
    ctx.restore();
  } else if (sc === 'fold_deck_ride_on' || sc === 'sunrise_horizon_fin') {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    const sunY = H * 0.56;
    const sunG = ctx.createRadialGradient(cx, sunY, H * 0.02, cx, sunY, H * 0.46);
    sunG.addColorStop(0, '#ffffff'); sunG.addColorStop(0.22, '#ffea78'); sunG.addColorStop(0.58, '#f8682a'); sunG.addColorStop(1, 'rgba(200, 40, 20, 0)');
    ctx.fillStyle = sunG; ctx.beginPath(); ctx.arc(cx, sunY, H * 0.46, 0, Math.PI * 2); ctx.fill();

    ctx.fillStyle = '#1c0c08';
    ctx.beginPath(); ctx.moveTo(-padX, H * 0.72); ctx.quadraticCurveTo(W * 0.35, H * 0.66, cx, H * 0.70);
    ctx.quadraticCurveTo(W * 0.75, H * 0.74, W + padX, H * 0.68); ctx.lineTo(W + padX, H * 1.2); ctx.lineTo(-padX, H * 1.2); ctx.closePath(); ctx.fill();

    const prog = sc === 'fold_deck_ride_on' ? clamp((t - 256.43) / 5.8, 0, 1) : clamp((t - 262.27) / 22.0, 0, 1);
    const hx = W * (0.25 + prog * 0.52), hy = H * 0.66;
    drawGallopingHorse(ctx, hx, hy, H * 0.32, t, true);
    drawBlackCat(ctx, hx - W * 0.11, hy + H * 0.08, H * 0.16, t, true);
    ctx.restore();
  } else {
    drawAtmosphere(ctx, W, H, t, audio, act);
    ctx.save();
    drawDrifter(ctx, cx - W * 0.16, H * 0.56, H * 0.38, t, 'idle');
    drawStranger(ctx, cx + W * 0.16, H * 0.56, H * 0.40, t, false, audio);
    ctx.restore();
  }
}
"""

WORKER_JS = r"""import { parentPort, workerData } from 'node:worker_threads';
import { createCanvas, GlobalFonts } from '@napi-rs/canvas';
import { WORD_PALETTES, buildActs, resolveWordStyle } from './data.js';
import { drawStoryScene } from './scenes.js';

const { W, H, fps, mapping, audioCurves, fontEntries } = workerData;

for (const [fam, fp] of fontEntries) {
  try { GlobalFonts.registerFromPath(fp, fam); } catch {}
}

const ACTS = buildActs(mapping.duration_sec);
const LINE_BY_IDX = new Map(mapping.lines.map((l) => [l.line_index, l]));

const canvas = createCanvas(W, H);
const ctx = canvas.getContext('2d');

const bloomW = Math.max(160, Math.round(W / 6));
const bloomH = Math.max(90, Math.round(H / 6));
const bloomCanvas = createCanvas(bloomW, bloomH);
const bloomCtx = bloomCanvas.getContext('2d');

const letterboxH = Math.round(H * 0.11);

function sampleAudio(t) {
  const idx = t * audioCurves.fps;
  const len = audioCurves.beat.length;
  const i0 = Math.max(0, Math.min(len - 1, Math.floor(idx)));
  const i1 = Math.min(len - 1, i0 + 1);
  const f = Math.max(0, Math.min(1, idx - i0));
  const lerp = (arr) => arr[i0] * (1 - f) + arr[i1] * f;
  return {
    rms: lerp(audioCurves.rms), bass: lerp(audioCurves.bass),
    mid: lerp(audioCurves.mid), high: lerp(audioCurves.high), beat: lerp(audioCurves.beat),
  };
}

function findAct(t) {
  for (let i = 0; i < ACTS.length; i++) {
    if (t >= ACTS[i].start && t < ACTS[i].end) return ACTS[i];
  }
  return ACTS[ACTS.length - 1];
}

function findActiveWord(t) {
  const words = mapping.words;
  let lo = 0, hi = words.length - 1, cand = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (words[mid].start <= t) { cand = mid; lo = mid + 1; }
    else hi = mid - 1;
  }
  if (cand === -1) return [-1, 0];
  const w = words[cand];
  if (t <= w.end || (t - w.end) < 0.95) return [cand, t - w.start];
  return [-1, 0];
}

function drawIntroTitleCard(t, beat) {
  if (t < 8.0 || t > 21.0) return;
  const fade = Math.min(1, (t - 8.0) / 2.0) * Math.min(1, Math.max(0, (21.0 - t) / 2.0));
  if (fade <= 0.02) return;

  ctx.save();
  ctx.globalAlpha = fade;
  ctx.translate(W * 0.5, H * 0.36);

  ctx.fillStyle = 'rgba(16, 10, 8, 0.78)';
  ctx.fillRect(-W * 0.35, -H * 0.16, W * 0.7, H * 0.32);
  ctx.strokeStyle = '#d4a240'; ctx.lineWidth = Math.max(2, H * 0.004);
  ctx.strokeRect(-W * 0.35, -H * 0.16, W * 0.7, H * 0.32);
  ctx.strokeStyle = 'rgba(212, 162, 64, 0.4)'; ctx.lineWidth = Math.max(1, H * 0.002);
  ctx.strokeRect(-W * 0.34, -H * 0.145, W * 0.68, H * 0.29);

  ctx.shadowColor = '#ff3820';
  ctx.shadowBlur = 18 + beat * 12;
  ctx.font = `bold ${Math.round(H * 0.062)}px "Rye", Georgia, serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillStyle = '#fffae8';
  ctx.fillText("THE GAMBLER'S", 0, -H * 0.045);

  ctx.font = `bold ${Math.round(H * 0.078)}px "Pirata One", Georgia, serif`;
  ctx.fillStyle = '#d8182a';
  ctx.fillText("DEAD MAN'S HAND", 0, H * 0.045);
  ctx.shadowBlur = 0;

  ctx.restore();
}

function drawKineticLyrics(activeIdx, t, audio) {
  if (activeIdx < 0) return;
  const wObj = mapping.words[activeIdx];
  const lnObj = LINE_BY_IDX.get(wObj.line_index);
  if (!lnObj) return;

  const isChorus = Boolean(lnObj.is_chorus) || lnObj.stanza_index === 1 || lnObj.stanza_index === 3 || lnObj.stanza_index === 5 || /dead man/i.test(lnObj.text || '');
  const age = t - wObj.start;
  const dur = Math.max(0.12, wObj.end - wObj.start);
  const prog = Math.min(1, age / dur);
  const fade = t <= wObj.end ? 1 : Math.max(0, 1 - (t - wObj.end) / 0.85);

  if (isChorus) {
    ctx.save();
    ctx.globalAlpha = fade;
    ctx.translate(W * 0.5, H * 0.74);
    const pulse = 1.0 + 0.06 * audio.beat + 0.04 * Math.sin(prog * Math.PI);
    ctx.scale(pulse, pulse);

    const [fontFam, palKey] = resolveWordStyle(wObj.word, lnObj.stanza_index);
    const pal = WORD_PALETTES[palKey] || WORD_PALETTES.blood_crimson;
    const text = (lnObj.text || '').toUpperCase();
    const maxChorusW = W * 0.82;
    let fontSize = Math.round(H * 0.082);
    ctx.font = `bold ${fontSize}px "${fontFam}", Georgia, serif`;
    const measured = ctx.measureText(text).width;
    if (measured > maxChorusW && measured > 0) {
      fontSize = Math.max(16, Math.floor(fontSize * (maxChorusW / measured)));
      ctx.font = `bold ${fontSize}px "${fontFam}", Georgia, serif`;
    }

    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.strokeStyle = '#0e0608'; ctx.lineWidth = Math.max(4, Math.round(fontSize * 0.14));
    ctx.lineJoin = 'round';
    ctx.strokeText(text, 0, 0);
    ctx.shadowColor = pal[4]; ctx.shadowBlur = 20 + audio.beat * 14;
    ctx.fillStyle = pal[0]; ctx.fillText(text, 0, 0);
    ctx.shadowBlur = 0;

    ctx.restore();
    return;
  }

  const ribbonY = H - letterboxH - H * 0.062;
  const ribbonW = W * 0.84;
  ctx.save();
  ctx.fillStyle = 'rgba(16, 12, 10, 0.86)';
  ctx.fillRect(W * 0.08, ribbonY - H * 0.042, ribbonW, H * 0.084);
  ctx.strokeStyle = '#c49a46'; ctx.lineWidth = Math.max(1.5, H * 0.003);
  ctx.strokeRect(W * 0.08, ribbonY - H * 0.042, ribbonW, H * 0.084);

  const words = lnObj.words || [wObj];
  const curPos = wObj.word_in_line ?? 0;
  const baseSize = Math.round(H * 0.034);
  const activeSize = Math.round(H * 0.042);

  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';

  const measureTokens = (scale = 1) => {
    const gap = W * 0.012 * scale;
    let total = 0;
    const items = words.map((item, i) => {
      const isAct = i === curPos;
      const [fontFam, palKey] = resolveWordStyle(item.word, lnObj.stanza_index);
      const sz = Math.round((isAct ? activeSize : baseSize) * scale);
      const font = isAct ? `bold ${sz}px "${fontFam}", Georgia, serif` : `bold ${sz}px "IM Fell English SC", Georgia, serif`;
      ctx.font = font;
      const w = ctx.measureText(item.word).width;
      total += w + (i > 0 ? gap : 0);
      return { word: item.word, isAct, font, palKey, w };
    });
    return { items, total, gap };
  };

  let layout = measureTokens(1);
  if (layout.total > ribbonW * 0.92 && layout.total > 0) {
    layout = measureTokens((ribbonW * 0.92) / layout.total);
  }

  let cursorX = W * 0.5 - layout.total * 0.5;
  for (let i = 0; i < layout.items.length; i++) {
    const it = layout.items[i];
    const itemX = cursorX + it.w * 0.5;
    cursorX += it.w + layout.gap;
    ctx.font = it.font;

    if (i < curPos) {
      ctx.fillStyle = '#a69a88';
      ctx.fillText(it.word, itemX, ribbonY);
    } else if (it.isAct) {
      const pal = WORD_PALETTES[it.palKey] || WORD_PALETTES.molten_gold;
      ctx.save();
      const bounce = -Math.sin(prog * Math.PI) * H * 0.010;
      ctx.translate(itemX, ribbonY + bounce);
      ctx.shadowColor = pal[4]; ctx.shadowBlur = 16;
      ctx.fillStyle = pal[0];
      ctx.fillText(it.word, 0, 0);
      ctx.restore();
    } else {
      ctx.fillStyle = '#5e554a';
      ctx.fillText(it.word, itemX, ribbonY);
    }
  }

  ctx.restore();
}

function drawLetterboxBars(act, t) {
  ctx.save();
  ctx.fillStyle = '#060408';
  ctx.fillRect(0, 0, W, letterboxH);
  ctx.fillRect(0, H - letterboxH, W, letterboxH);

  ctx.strokeStyle = '#8a6e30'; ctx.lineWidth = Math.max(1.5, H * 0.002);
  ctx.beginPath();
  ctx.moveTo(0, letterboxH); ctx.lineTo(W, letterboxH);
  ctx.moveTo(0, H - letterboxH); ctx.lineTo(W, H - letterboxH);
  ctx.stroke();

  ctx.fillStyle = '#d2b46a';
  ctx.font = `bold ${Math.round(H * 0.024)}px "IM Fell English SC", Georgia, serif`;
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  ctx.fillText(act.name.toUpperCase(), W * 0.04, letterboxH * 0.5);

  const mins = Math.floor(t / 60);
  const secs = Math.floor(t % 60).toString().padStart(2, '0');
  ctx.textAlign = 'right';
  ctx.fillText(`SCENE ${act.id + 1}  •  ${mins}:${secs}`, W * 0.96, letterboxH * 0.5);

  ctx.restore();
}

export function renderFrameRGBA(frameIdx, options = {}) {
  const t = frameIdx / fps;
  const audio = sampleAudio(t);
  const act = findAct(t);
  const [activeIdx] = findActiveWord(t);

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#08060c';
  ctx.fillRect(0, 0, W, H);

  ctx.save();
  const cam = act.cam || {};
  const actSpan = Math.max(0.5, act.end - act.start);
  const actProg = Math.max(0, Math.min(1, (t - act.start) / actSpan));
  const z = (Number.isFinite(cam.z) ? cam.z : 1.04) + actProg * 0.03;
  const panX = Number.isFinite(cam.panX) ? cam.panX : 0.0;
  const panY = Number.isFinite(cam.panY) ? cam.panY : 0.0;
  const dutch = Number.isFinite(cam.dutch) ? cam.dutch : 0.0;

  const shake = (act.scene.includes('storm') ? Math.sin(t * 37) * (H * 0.002) : 0) + audio.beat * (H * 0.003);
  ctx.translate(W * 0.5 + panX * W + shake, H * 0.5 + panY * H);
  ctx.scale(z, z);
  ctx.rotate((dutch * Math.PI) / 180);
  ctx.translate(-W * 0.5, -H * 0.5);

  drawStoryScene(ctx, W, H, t, audio, act);
  ctx.restore();

  drawIntroTitleCard(t, audio.beat);
  drawKineticLyrics(activeIdx, t, audio);
  drawLetterboxBars(act, t);

  bloomCtx.clearRect(0, 0, bloomW, bloomH);
  try { bloomCtx.filter = 'blur(6px) brightness(1.15)'; } catch {}
  bloomCtx.drawImage(canvas, 0, 0, bloomW, bloomH);
  try { bloomCtx.filter = 'none'; } catch {}

  ctx.save();
  ctx.globalCompositeOperation = 'screen';
  ctx.globalAlpha = 0.14 + 0.10 * audio.beat;
  ctx.drawImage(bloomCanvas, 0, 0, W, H);
  ctx.restore();

  if (!options.noFade) {
    let fade = 1;
    if (t < 1.0) fade = Math.max(0, t);
    else if (t > mapping.duration_sec - 4.0) fade = Math.max(0, (mapping.duration_sec - t) / 4.0);
    if (fade < 0.999) {
      ctx.fillStyle = `rgba(0,0,0,${(1 - fade).toFixed(4)})`;
      ctx.fillRect(0, 0, W, H);
    }
  }

  return ctx.getImageData(0, 0, W, H).data;
}

if (parentPort) {
  parentPort.on('message', ({ frameIdx, still, noFade }) => {
    const rgba = renderFrameRGBA(frameIdx, { noFade });
    if (still) {
      canvas.encode('png').then((png) => parentPort.postMessage({ frameIdx, png }));
      return;
    }
    const buf = rgba.buffer.slice(rgba.byteOffset, rgba.byteOffset + rgba.byteLength);
    parentPort.postMessage({ frameIdx, buf }, [buf]);
  });
}
"""

RENDER_MJS = r"""#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { createCanvas, loadImage } from '@napi-rs/canvas';
import { GOOGLE_FONTS, SPRITE_SVG, exportSpriteSvg, buildActs } from './data.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const opts = {
    mapping: 'song_mapping.json',
    audio: 'song.mp3',
    output: 'dead_mans_hand_mv.mp4',
    width: 1920,
    height: 1080,
    fps: 30,
    start: 0,
    duration: 0,
    preview: false,
    still: null,
    storyboard: false,
    offline: false,
    fontsDir: 'fonts',
    workers: Math.max(1, Math.min(os.cpus().length, 12)),
    exportSvg: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '--mapping') opts.mapping = next();
    else if (a === '--audio') opts.audio = next();
    else if (a === '--output') opts.output = next();
    else if (a === '--width') opts.width = Number(next());
    else if (a === '--height') opts.height = Number(next());
    else if (a === '--fps') opts.fps = Number(next());
    else if (a === '--start') opts.start = Number(next());
    else if (a === '--duration') opts.duration = Number(next());
    else if (a === '--fonts-dir') opts.fontsDir = next();
    else if (a === '--workers') opts.workers = Math.max(1, Number(next()));
    else if (a === '--export-svg') opts.exportSvg = next();
    else if (a === '--still') opts.still = Number(next());
    else if (a === '--storyboard') opts.storyboard = true;
    else if (a === '--preview') opts.preview = true;
    else if (a === '--offline') opts.offline = true;
  }
  if (opts.preview) {
    if (!argv.includes('--width')) opts.width = 960;
    if (!argv.includes('--height')) opts.height = 540;
    if (!argv.includes('--fps')) opts.fps = 24;
  }
  return opts;
}

function resolveExisting(relOrAbs) {
  const tries = [relOrAbs, path.resolve(process.cwd(), relOrAbs), path.resolve(__dirname, relOrAbs), path.resolve(__dirname, '..', relOrAbs)];
  return tries.find((p) => p && fs.existsSync(p)) || null;
}

function fftMagnitude(samples, winSize = 1024) {
  const re = new Float32Array(winSize), im = new Float32Array(winSize);
  for (let i = 0; i < winSize; i++) re[i] = samples[i];
  let j = 0;
  for (let i = 1; i < winSize; i++) {
    let bit = winSize >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let size = 2; size <= winSize; size <<= 1) {
    const half = size >> 1, step = (-2 * Math.PI) / size;
    const wReStep = Math.cos(step), wImStep = Math.sin(step);
    for (let i = 0; i < winSize; i += size) {
      let wRe = 1, wIm = 0;
      for (let k = 0; k < half; k++) {
        const idx = i + k + half;
        const tRe = wRe * re[idx] - wIm * im[idx];
        const tIm = wRe * im[idx] + wIm * re[idx];
        re[idx] = re[i + k] - tRe; im[idx] = im[i + k] - tIm;
        re[i + k] += tRe; im[i + k] += tIm;
        const nextRe = wRe * wReStep - wIm * wImStep;
        wIm = wRe * wImStep + wIm * wReStep;
        wRe = nextRe;
      }
    }
  }
  const mags = new Float32Array(winSize / 2 + 1);
  for (let i = 0; i < mags.length; i++) mags[i] = Math.hypot(re[i], im[i]);
  return mags;
}

function smooth1D(arr, radius) {
  if (radius <= 1 || arr.length < 3) return arr;
  const k = new Float32Array(radius * 2 + 1);
  let sum = 0;
  for (let i = 0; i < k.length; i++) { k[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (k.length - 1))); sum += k[i]; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    let acc = 0;
    for (let j = -radius; j <= radius; j++) acc += arr[Math.max(0, Math.min(arr.length - 1, i + j))] * k[j + radius];
    out[i] = acc;
  }
  return out;
}

function normCurve(arr) {
  const sorted = Float32Array.from(arr).sort();
  const lo = sorted[Math.floor(sorted.length * 0.05)] || 0;
  const hi = (sorted[Math.floor(sorted.length * 0.985)] || 1) + 1e-6;
  const denom = Math.max(hi - lo, 1e-6);
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = Math.max(0, Math.min(1.25, (arr[i] - lo) / denom));
  return smooth1D(out, 2);
}

async function analyzeAudio(audioPath, durationSec, fps) {
  const nFrames = Math.max(1, Math.ceil(durationSec * fps));
  if (audioPath && fs.existsSync(audioPath)) {
    try {
      const sr = 22050, win = 1024;
      const chunks = [];
      const ff = spawn('ffmpeg', ['-v', 'error', '-i', audioPath, '-ac', '1', '-ar', String(sr), '-f', 'f32le', 'pipe:1']);
      ff.stdout.on('data', (d) => chunks.push(d));
      const [code] = await once(ff, 'close');
      if (code === 0 && chunks.length) {
        const raw = Buffer.concat(chunks);
        const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
        const samples = new Float32Array(ab, 0, Math.floor(ab.byteLength / 4));
        if (samples.length > sr) {
          console.log(`[Audio] Analyzed '${path.basename(audioPath)}' (${(samples.length / sr).toFixed(2)}s @ ${sr}Hz)`);
          const hann = new Float32Array(win);
          for (let i = 0; i < win; i++) hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (win - 1)));
          const binHz = sr / win;
          const b0 = Math.max(1, Math.floor(25 / binHz)), b1 = Math.ceil(165 / binHz);
          const m0 = b1 + 1, m1 = Math.ceil(2000 / binHz);
          const h0 = m1 + 1, h1 = Math.min(win / 2, Math.ceil(8500 / binHz));
          const rms = new Float32Array(nFrames), bass = new Float32Array(nFrames), mid = new Float32Array(nFrames), high = new Float32Array(nFrames);
          const chunk = new Float32Array(win);

          for (let i = 0; i < nFrames; i++) {
            const s0 = Math.max(0, Math.floor((i / fps) * sr) - win / 2);
            let sq = 0;
            for (let k = 0; k < win; k++) {
              const v = s0 + k < samples.length ? samples[s0 + k] : 0;
              sq += v * v;
              chunk[k] = v * hann[k];
            }
            rms[i] = Math.sqrt(sq / win + 1e-12);
            const mag = fftMagnitude(chunk, win);
            let bs = 0, ms = 0, hs = 0;
            for (let k = b0; k <= b1; k++) bs += mag[k];
            for (let k = m0; k <= m1; k++) ms += mag[k];
            for (let k = h0; k <= h1; k++) hs += mag[k];
            bass[i] = bs / Math.max(1, b1 - b0 + 1);
            mid[i] = ms / Math.max(1, m1 - m0 + 1);
            high[i] = hs / Math.max(1, h1 - h0 + 1);
          }

          const rmsN = normCurve(rms), bassN = normCurve(bass), midN = normCurve(mid), highN = normCurve(high);
          const flux = new Float32Array(nFrames);
          for (let i = 1; i < nFrames; i++) flux[i] = Math.max(0, (bassN[i] * 0.7 + rmsN[i] * 0.3) - (bassN[i - 1] * 0.7 + rmsN[i - 1] * 0.3));
          const thr = smooth1D(flux, Math.max(3, Math.floor(fps * 0.35)));
          const beat = new Float32Array(nFrames);
          const decay = Math.exp(-5.5 / fps);
          let val = 0;
          for (let i = 0; i < nFrames; i++) {
            const onset = Math.max(0, Math.min(1, (flux[i] - (thr[i] * 1.35 + 0.02)) * 6.5));
            val = Math.max(onset, val * decay);
            beat[i] = val;
          }
          return { fps, rms: Array.from(rmsN), bass: Array.from(bassN), mid: Array.from(midN), high: Array.from(highN), beat: Array.from(beat) };
        }
      }
    } catch (e) {
      console.warn(`[Audio] Warning: FFT failed (${e.message}); using Western rhythm pulse.`);
    }
  }
  const rms = [], bass = [], mid = [], high = [], beat = [];
  for (let i = 0; i < nFrames; i++) {
    const ph = (i / fps) * (112 / 60) * Math.PI * 2;
    const bt = Math.pow(Math.max(0, Math.sin(ph)), 4);
    beat.push(bt); rms.push(0.42 + 0.22 * Math.sin(ph * 0.5) + 0.2 * bt);
    bass.push(0.4 + 0.45 * bt); mid.push(0.45 + 0.2 * Math.cos(ph * 0.25));
    high.push(0.35 + 0.3 * Math.pow(Math.max(0, Math.cos(ph * 2)), 3));
  }
  return { fps, rms, bass, mid, high, beat };
}

function isValidFontBytes(buf) {
  if (!buf || buf.length < 256) return false;
  const h = buf.subarray(0, 4).toString('hex');
  const txt = buf.subarray(0, 4).toString('ascii');
  return h === '00010000' || txt === 'OTTO' || txt === 'true' || txt === 'ttcf';
}

async function ensureAllFonts(fontsDirOpt, offline) {
  const localDir = resolveExisting(fontsDirOpt) || path.resolve(__dirname, fontsDirOpt);
  fs.mkdirSync(localDir, { recursive: true });
  const ua = 'Mozilla/4.0 (compatible; MSIE 8.0; Windows NT 6.1)';
  const entries = [];
  let cached = 0, downloaded = 0;

  const missing = [];
  for (const [fam, wt] of GOOGLE_FONTS) {
    const safe = fam.replace(/[^A-Za-z0-9]+/g, '_').replace(/^_|_$/g, '') + '.ttf';
    const fp = path.join(localDir, safe);
    if (fs.existsSync(fp) && fs.statSync(fp).size > 1000) {
      entries.push([fam, fp]);
      cached++;
    } else {
      missing.push([fam, wt, fp]);
    }
  }

  if (missing.length && !offline) {
    console.log(`[Fonts] Downloading ${missing.length} Google Fonts TTFs into '${localDir}'...`);
    const pool = 8;
    for (let i = 0; i < missing.length; i += pool) {
      await Promise.all(missing.slice(i, i + pool).map(async ([fam, wt, fp]) => {
        const enc = encodeURIComponent(fam).replace(/%20/g, '+');
        const urls = wt
          ? [`https://fonts.googleapis.com/css2?family=${enc}:wght@${wt}`, `https://fonts.googleapis.com/css2?family=${enc}`]
          : [`https://fonts.googleapis.com/css2?family=${enc}`];
        for (const cssUrl of urls) {
          try {
            const cr = await fetch(cssUrl, { headers: { 'User-Agent': ua } });
            if (!cr.ok) continue;
            const css = await cr.text();
            const m = css.match(/\/\*\s*latin\s*\*\/\s*@font-face\s*\{[^}]*url\((https:\/\/[^)]+\.(?:ttf|otf))\)/i)
              || css.match(/url\((https:\/\/[^)]+\.(?:ttf|otf))\)/i);
            if (!m) continue;
            const fr = await fetch(m[1], { headers: { 'User-Agent': ua } });
            if (!fr.ok) continue;
            const buf = Buffer.from(await fr.arrayBuffer());
            if (isValidFontBytes(buf)) {
              fs.writeFileSync(fp, buf);
              entries.push([fam, fp]);
              downloaded++;
              return;
            }
          } catch {}
        }
      }));
    }
  }
  console.log(`[Fonts] Ready: ${cached} cached, ${downloaded} downloaded (${entries.length}/${GOOGLE_FONTS.length} active).`);
  return entries;
}

function loadNormalizedMapping(mappingPath) {
  const data = JSON.parse(fs.readFileSync(mappingPath, 'utf8'));
  const words = data.words || [];
  const lines = data.lines || [];
  const byLine = new Map();
  for (const w of words) {
    if (!byLine.has(w.line_index)) byLine.set(w.line_index, []);
    byLine.get(w.line_index).push(w);
  }
  for (const l of lines) {
    if (!l.words) l.words = byLine.get(l.line_index) || [];
    l.words.forEach((w, idx) => { if (w.word_in_line === undefined) w.word_in_line = idx; });
  }
  if (!data.duration_sec && words.length) data.duration_sec = words[words.length - 1].end + 4.0;
  return data;
}

async function renderStoryboardSheet(sharedData, outPath) {
  const acts = buildActs(sharedData.mapping.duration_sec);
  const cols = 4;
  const rows = Math.ceil(acts.length / cols);
  const thumbW = 640;
  const thumbH = 360;
  const pad = 24;
  const labelH = 64;

  const totalW = cols * thumbW + (cols + 1) * pad;
  const totalH = rows * (thumbH + labelH) + (rows + 1) * pad + 120;

  const sbCanvas = createCanvas(totalW, totalH);
  const sbCtx = sbCanvas.getContext('2d');

  sbCtx.fillStyle = '#100c14';
  sbCtx.fillRect(0, 0, totalW, totalH);

  sbCtx.fillStyle = '#f4e2b8';
  sbCtx.font = 'bold 44px "Rye", Georgia, serif';
  sbCtx.textAlign = 'center';
  sbCtx.fillText("THE GAMBLER'S DEAD MAN HAND — MASTER STORYBOARD", totalW * 0.5, 70);

  const w = new Worker(path.join(__dirname, 'worker.js'), { workerData: sharedData });

  for (let i = 0; i < acts.length; i++) {
    const act = acts[i];
    const clampedEnd = Math.min(act.end, sharedData.mapping.duration_sec);
    const tMid = Math.max(0.1, Math.min(sharedData.mapping.duration_sec - 0.5, (act.start + Math.max(act.start + 0.5, clampedEnd)) * 0.5));
    const fIdx = Math.round(tMid * sharedData.fps);

    w.postMessage({ frameIdx: fIdx, still: true, noFade: true });
    const [{ png }] = await once(w, 'message');
    const img = await loadImage(png);

    const r = Math.floor(i / cols);
    const c = i % cols;
    const x = pad + c * (thumbW + pad);
    const y = 120 + pad + r * (thumbH + labelH + pad);

    sbCtx.drawImage(img, x, y, thumbW, thumbH);

    sbCtx.strokeStyle = '#8c7042'; sbCtx.lineWidth = 3;
    sbCtx.strokeRect(x, y, thumbW, thumbH);

    sbCtx.fillStyle = '#1c1622';
    sbCtx.fillRect(x, y + thumbH, thumbW, labelH);
    sbCtx.strokeStyle = '#483a24'; sbCtx.lineWidth = 1;
    sbCtx.strokeRect(x, y + thumbH, thumbW, labelH);

    sbCtx.fillStyle = '#ffdf88';
    sbCtx.font = 'bold 20px "IM Fell English SC", serif';
    sbCtx.textAlign = 'left';
    sbCtx.fillText(`[${act.start.toFixed(1)}s] ${act.name}`, x + 14, y + thumbH + 28);

    sbCtx.fillStyle = '#b4a694';
    sbCtx.font = '16px serif';
    sbCtx.fillText(`Scene: ${act.scene} • Mood: ${act.mood}`, x + 14, y + thumbH + 52);
  }

  await w.terminate();
  const pngBuffer = await sbCanvas.encode('png');
  fs.writeFileSync(outPath, pngBuffer);
  console.log(`[Storyboard] Saved ${cols}x${rows} Master Contact Sheet (${totalW}x${totalH}) to '${outPath}'!`);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.exportSvg) {
    fs.mkdirSync(opts.exportSvg, { recursive: true });
    for (const name of Object.keys(SPRITE_SVG)) {
      fs.writeFileSync(path.join(opts.exportSvg, `${name}.svg`), exportSpriteSvg(name), 'utf8');
    }
    console.log(`[SVG] Exported ${Object.keys(SPRITE_SVG).length} vector files to '${opts.exportSvg}'`);
  }

  const mappingPath = resolveExisting(opts.mapping);
  if (!mappingPath) {
    console.error(`Error: Could not find '${opts.mapping}'. Place song_mapping.json in your folder or pass --mapping.`);
    process.exit(1);
  }
  const audioPath = resolveExisting(opts.audio);
  if (!audioPath) console.log(`[Audio] Note: '${opts.audio}' not found; rendering with synthetic Western rhythm.`);

  const mapping = loadNormalizedMapping(mappingPath);
  const audioCurves = await analyzeAudio(audioPath, mapping.duration_sec, opts.fps);
  const fontEntries = await ensureAllFonts(opts.fontsDir, opts.offline);

  const sharedData = { W: opts.width, H: opts.height, fps: opts.fps, mapping, audioCurves, fontEntries };

  if (opts.storyboard) {
    const outPng = opts.output.endsWith('.png') ? opts.output : `${opts.output.replace(/\.mp4$/, '')}_storyboard.png`;
    await renderStoryboardSheet(sharedData, outPng);
    return;
  }

  if (opts.still !== null) {
    const fIdx = Math.max(0, Math.round(opts.still * opts.fps));
    const w = new Worker(path.join(__dirname, 'worker.js'), { workerData: sharedData });
    w.postMessage({ frameIdx: fIdx, still: true });
    const [{ png }] = await once(w, 'message');
    const outPng = opts.output.endsWith('.png') ? opts.output : `${opts.output.replace(/\.mp4$/, '')}.png`;
    fs.writeFileSync(outPng, png);
    await w.terminate();
    console.log(`[Still] Saved ${opts.width}x${opts.height} frame @ ${opts.still}s to '${outPng}'`);
    return;
  }

  const t0 = Math.max(0, opts.start);
  const t1 = opts.duration > 0 ? Math.min(mapping.duration_sec, t0 + opts.duration) : mapping.duration_sec;
  const f0 = Math.round(t0 * opts.fps);
  const f1 = Math.round(t1 * opts.fps);
  const totalFrames = Math.max(1, f1 - f0);
  const nWorkers = Math.min(opts.workers, totalFrames);

  const ffArgs = [
    '-y', '-v', 'warning',
    '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${opts.width}x${opts.height}`, '-r', String(opts.fps),
    '-i', 'pipe:0',
  ];
  if (audioPath) {
    ffArgs.push('-ss', t0.toFixed(3), '-t', (t1 - t0).toFixed(3), '-i', audioPath, '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', '320k', '-shortest');
  } else {
    ffArgs.push('-map', '0:v:0');
  }
  ffArgs.push(
    '-c:v', 'libx264', '-preset', opts.preview ? 'veryfast' : 'medium',
    '-crf', opts.preview ? '20' : '16',
    '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
    opts.output,
  );

  console.log(`[Render] ${opts.width}x${opts.height} @ ${opts.fps}fps | ${nWorkers} CPU workers | ${t0.toFixed(2)}s -> ${t1.toFixed(2)}s (${totalFrames} frames) -> ${opts.output}`);
  const ffmpeg = spawn('ffmpeg', ffArgs, { stdio: ['pipe', 'inherit', 'inherit'] });
  ffmpeg.on('error', (e) => { throw new Error(`FFmpeg error: ${e.message}`); });
  ffmpeg.stdin.on('error', (e) => { if (e.code !== 'EPIPE') console.error('[FFmpeg]', e.message); });

  const workers = Array.from({ length: nWorkers }, () => new Worker(path.join(__dirname, 'worker.js'), { workerData: sharedData }));
  const idleWorkers = [...workers];
  const pending = new Map();
  let nextAssign = f0, nextWrite = f0, written = 0, pumping = false;
  const tStart = Date.now();

  process.on('SIGINT', async () => {
    try { ffmpeg.kill('SIGTERM'); } catch {}
    await Promise.all(workers.map((w) => w.terminate()));
    process.exit(130);
  });

  function dispatch() {
    while (idleWorkers.length && nextAssign < f1 && pending.size < nWorkers * 2) {
      const w = idleWorkers.pop();
      w.postMessage({ frameIdx: nextAssign++, still: false });
    }
  }

  async function drainOrdered() {
    if (pumping) return;
    pumping = true;
    try {
      while (pending.has(nextWrite)) {
        const ab = pending.get(nextWrite);
        pending.delete(nextWrite++);
        if (!ffmpeg.stdin.write(Buffer.from(ab))) await once(ffmpeg.stdin, 'drain');
        written++;
        if (written % Math.max(1, Math.round(opts.fps * 4)) === 0 || written === totalFrames) {
          const el = (Date.now() - tStart) / 1000;
          const curFps = written / Math.max(el, 1e-4);
          const eta = (totalFrames - written) / Math.max(curFps, 1e-4);
          console.log(`  Progress: ${written}/${totalFrames} (${((100 * written) / totalFrames).toFixed(1)}%) | ${curFps.toFixed(2)} fps | ETA ${eta.toFixed(1)}s`);
        }
      }
      dispatch();
      if (written === totalFrames) ffmpeg.stdin.end();
    } finally {
      pumping = false;
    }
  }

  await new Promise((resolve, reject) => {
    ffmpeg.once('close', (code) => (code === 0 ? resolve() : reject(new Error(`FFmpeg exited ${code}`))));
    for (const w of workers) {
      w.on('message', ({ frameIdx, buf }) => {
        pending.set(frameIdx, buf);
        idleWorkers.push(w);
        drainOrdered().catch(reject);
      });
      w.on('error', reject);
    }
    dispatch();
  });

  await Promise.all(workers.map((w) => w.terminate()));
  console.log(`[Done] Saved '${opts.output}' in ${((Date.now() - tStart) / 1000).toFixed(1)}s!`);
}

main().catch((err) => {
  console.error('[Fatal]', err);
  process.exit(1);
});
"""


def write_project(project_dir: str) -> None:
    os.makedirs(project_dir, exist_ok=True)
    files = {
        os.path.join(project_dir, "package.json"): PACKAGE_JSON,
        os.path.join(project_dir, "data.js"): DATA_JS,
        os.path.join(project_dir, "scenes.js"): SCENES_JS,
        os.path.join(project_dir, "worker.js"): WORKER_JS,
        os.path.join(project_dir, "render.mjs"): RENDER_MJS,
    }
    for path_out, content in files.items():
        with open(path_out, "w", encoding="utf-8", newline="\n") as f:
            f.write(content.lstrip("\n"))
    if os.name != "nt":
        os.chmod(os.path.join(project_dir, "render.mjs"), 0o755)

    print(f"[Builder] Generated Western Gothic Node.js project in '{os.path.abspath(project_dir)}'")


def check_tools() -> None:
    for tool in ("node", "npm"):
        if not shutil.which(tool):
            sys.exit(
                f"Error: '{tool}' not found on PATH.\n"
                "Install Node.js 18+ from https://nodejs.org (or `brew install node` / `winget install OpenJS.NodeJS.LTS`)."
            )
    if not shutil.which("ffmpeg"):
        sys.exit(
            "Error: 'ffmpeg' not found on PATH.\n"
            "Install FFmpeg: macOS `brew install ffmpeg` | Windows `winget install Gyan.FFmpeg` | Linux `sudo apt install ffmpeg`"
        )


def ensure_deps(project_dir: str) -> None:
    mod_dir = os.path.join(project_dir, "node_modules", "@napi-rs", "canvas")
    if not os.path.exists(mod_dir):
        print("[Builder] Installing @napi-rs/canvas (native Skia, zero browser)...")
        npm_bin = "npm.cmd" if os.name == "nt" else "npm"
        subprocess.run([npm_bin, "install"], cwd=project_dir, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description="The Gambler's Dead Man Hand — Pure Node.js Animated Short & Music Video.")
    p.add_argument("--project-dir", default="dead-mans-hand-mv", help="Target directory for the Node project")
    p.add_argument("--build-only", action="store_true", help="Only write files, do not install or run")
    p.add_argument("--mapping", default="song_mapping.json", help="Path to song_mapping.json")
    p.add_argument("--audio", default="song.mp3", help="Path to song.mp3")
    p.add_argument("--output", default="dead_mans_hand_mv.mp4", help="Output MP4 (or PNG with --still / --storyboard)")
    p.add_argument("--width", type=int, default=0, help="Override width")
    p.add_argument("--height", type=int, default=0, help="Override height")
    p.add_argument("--fps", type=float, default=0, help="Override FPS")
    p.add_argument("--start", type=float, default=0.0, help="Start time (seconds)")
    p.add_argument("--duration", type=float, default=0.0, help="Clip duration (seconds)")
    p.add_argument("--preview", action="store_true", help="Fast 960x540 @ 24fps preview render")
    p.add_argument("--still", type=float, default=None, help="Render a single PNG frame at N seconds")
    p.add_argument("--storyboard", action="store_true", help="Render a master graphic-novel storyboard contact sheet PNG")
    p.add_argument("--workers", type=int, default=0, help="CPU worker threads count")
    p.add_argument("--offline", action="store_true", help="Skip downloading Google Fonts")
    p.add_argument("--fonts-dir", default="fonts", help="Folder to cache Google Fonts TTFs")
    p.add_argument("--export-svg", default=None, help="Export 16 vector illustrations as .svg files")
    args = p.parse_args()

    write_project(args.project_dir)
    if args.build_only:
        print(f"[Builder] Project created successfully! Next steps:\n  cd {args.project_dir} && npm install && npm run preview")
        return

    check_tools()
    ensure_deps(args.project_dir)

    cmd = ["node", "render.mjs"]
    cmd += ["--mapping", os.path.abspath(args.mapping) if os.path.exists(args.mapping) else args.mapping]
    cmd += ["--audio", os.path.abspath(args.audio) if os.path.exists(args.audio) else args.audio]
    cmd += ["--output", os.path.abspath(args.output)]
    cmd += ["--fonts-dir", os.path.abspath(args.fonts_dir)]
    if args.width: cmd += ["--width", str(args.width)]
    if args.height: cmd += ["--height", str(args.height)]
    if args.fps: cmd += ["--fps", str(args.fps)]
    if args.start: cmd += ["--start", str(args.start)]
    if args.duration: cmd += ["--duration", str(args.duration)]
    if args.workers: cmd += ["--workers", str(args.workers)]
    if args.preview: cmd.append("--preview")
    if args.still is not None: cmd += ["--still", str(args.still)]
    if args.storyboard: cmd.append("--storyboard")
    if args.offline: cmd.append("--offline")
    if args.export_svg: cmd += ["--export-svg", os.path.abspath(args.export_svg)]

    subprocess.run(cmd, cwd=args.project_dir, check=True)


if __name__ == "__main__":
    main()
