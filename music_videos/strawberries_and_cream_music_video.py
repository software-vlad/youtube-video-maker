
#!/usr/bin/env python3
"""
Sgt. Pepper / Beatles-Inspired Psychedelic Music Video — Pure Node.js Builder & Runner
======================================================================================
Uses pure native Node.js + @napi-rs/canvas (Google Skia) + multi-core worker_threads + FFmpeg.
NO Chromium, NO Puppeteer, NO browser!

Usage:
  python build_and_run.py                         # Build + render 1080p MP4 (multi-core)
  python build_and_run.py --preview --start 55 --duration 18   # Fast 540p@24fps test clip
  python build_and_run.py --still 62.5 --output frame.png      # Instant single 1080p PNG frame
  python build_and_run.py --fps 60                # Silky 60fps 1080p render
  python build_and_run.py --build-only            # Only generate the Node project directory
"""

import argparse
import os
import shutil
import subprocess
import sys

PACKAGE_JSON = r"""{
  "name": "strawberries-and-cream-mv",
  "version": "2.0.0",
  "description": "Sgt. Pepper psychedelic music video generator (Pure Node.js + @napi-rs/canvas + FFmpeg)",
  "type": "module",
  "engines": {
    "node": ">=18.0.0"
  },
  "scripts": {
    "preview": "node render.mjs --preview --output preview_mv.mp4",
    "render": "node render.mjs --output strawberries_and_cream_mv.mp4",
    "render:60": "node render.mjs --fps 60 --output strawberries_and_cream_60fps.mp4"
  },
  "dependencies": {
    "@napi-rs/canvas": "^1.1.1"
  }
}
"""

DATA_JS = r"""// 42 Google Fonts, 63 Palettes, 93 Word Mappings, 14 Musical Acts, and 16 Vector SVG Illustrations.

export const GOOGLE_FONTS = [
  ['Shrikhand', null], ['Modak', null], ['Rubik Bubbles', null], ['Bagel Fat One', null],
  ['Cherry Bomb One', null], ['Caprasimo', null], ['Fraunces', '700'], ['Lobster', null],
  ['Pacifico', null], ['Oleo Script', '700'], ['Berkshire Swash', null], ['Yesteryear', null],
  ['Style Script', null], ['Yellowtail', null], ['Henny Penny', null], ['Mystery Quest', null],
  ['Fontdiner Swanky', null], ['Risque', null], ['Fascinate', null], ['Fascinate Inline', null],
  ['Limelight', null], ['Monoton', null], ['Poiret One', null], ['Cinzel Decorative', '700'],
  ['Abril Fatface', null], ['Spirax', null], ['DynaPuff', '700'], ['Chicle', null],
  ['Freckle Face', null], ['Titan One', null], ['Erica One', null], ['Chango', null],
  ['Luckiest Guy', null], ['Slackey', null], ['Rammetto One', null], ['Corben', '700'],
  ['Ultra', null], ['Bungee Shade', null], ['Righteous', null], ['Potta One', null],
  ['Chewy', null], ['Bangers', null],
];

// [fillTop, fillBottom, inkOutline, extrudedShadow, neonGlow]
export const WORD_PALETTES = {
  strawberry_ruby: ['#ffe1f0', '#ff266c', '#2d0620', '#7d0a44', '#ff55a0'],
  vanilla_cream: ['#fffce8', '#ffcdaf', '#481630', '#c34b82', '#ffdcc3'],
  peach_blush: ['#ffecaf', '#ff5c76', '#3a0c20', '#a52648', '#ff9682'],
  tangerine_zest: ['#fff57d', '#ff5f12', '#370e0c', '#b4280f', '#ff9b2d'],
  golden_honey: ['#fffaa5', '#f2940c', '#3a1606', '#96480a', '#ffcd37'],
  apricot_rose: ['#ffe8be', '#fc7369', '#380f1c', '#a83448', '#ffaf91'],
  cotton_candy: ['#ffebfa', '#ff6ed2', '#360c3a', '#5fb9f5', '#ffa5f0'],
  nectar_amber: ['#fff496', '#ff4e62', '#300a1c', '#a51c41', '#ffa55a'],
  prism_gold: ['#ffffe6', '#ffc341', '#260e30', '#7d37af', '#ffeb82'],
  molten_gold: ['#fffcaa', '#fa980f', '#2d1008', '#9b410c', '#ffd741'],
  sunbeam_amber: ['#fffcb9', '#ff7d23', '#340f0a', '#b93416', '#ffd255'],
  electric_beam: ['#ffffdc', '#6ef5ff', '#160e3a', '#f541af', '#aafaff'],
  neon_lemon: ['#faff82', '#6eff87', '#12241c', '#eb37aa', '#d2ff78'],
  halo_prism: ['#ffffff', '#b9ebff', '#231241', '#eb69d7', '#fff5dc'],
  solar_flare: ['#fff891', '#ff4b7d', '#320a1c', '#af2055', '#ffaf4b'],
  sunset_coral: ['#ffdca5', '#f85291', '#300a23', '#911e69', '#ff8c9b'],
  cerulean_dream: ['#e1faff', '#46b9ff', '#101641', '#8737d7', '#7de1ff'],
  twilight_rose: ['#ffdcf5', '#af69ff', '#1c0a3a', '#f555a5', '#e191ff'],
  tropic_magenta: ['#ffeb8c', '#ff2daf', '#2e082a', '#41b9eb', '#ff6ed7'],
  midnight_star: ['#f5f8ff', '#919bff', '#120a30', '#5523a5', '#c3d7ff'],
  lavender_dream: ['#fae8ff', '#a57dff', '#200c3e', '#eb5fb9', '#d2aaff'],
  lagoon_cyan: ['#dcfffa', '#23d7e1', '#0c2234', '#2069cd', '#5ff5f0'],
  aqua_ribbon: ['#d7fff5', '#37cdf5', '#0e1e38', '#9b4be1', '#6eebff'],
  magma_rose: ['#ffeb82', '#ff2a8a', '#300820', '#a5165f', '#ff7d91'],
  rainbow_pop: ['#ffeb78', '#ff55b9', '#1a0a2a', '#41c3f5', '#ffc8eb'],
  sky_violet: ['#e6f5ff', '#b973ff', '#1a0e3a', '#55c3f5', '#cda5ff'],
  opalescent_rose: ['#fff2fa', '#ff91d7', '#2e0e34', '#69d7eb', '#ffc3eb'],
  aqua_magenta: ['#8cfff5', '#ff4bc3', '#200a34', '#4b2db9', '#dc9bff'],
  nacre_pearl: ['#fffcff', '#cde8ff', '#26163e', '#eb9bdc', '#f5eeff'],
  psychedelic_teal: ['#9bffdc', '#23b9f5', '#101a38', '#f54ba5', '#6efaeb'],
  cosmic_earth: ['#91ffaf', '#37a5ff', '#101a3a', '#eb7341', '#6eebdc'],
  ocean_teal: ['#cdfffa', '#19b9d2', '#0e1c34', '#2d55c3', '#5febf5'],
  indigo_cyan: ['#b9faff', '#7d5fff', '#140c36', '#eb55af', '#9bd7ff'],
  cloud_pastel: ['#fff8fc', '#cde1ff', '#2a123a', '#f59bcd', '#f0ebff'],
  mint_lavender: ['#c3ffdc', '#c396ff', '#181436', '#5fcdc3', '#cdf5eb'],
  paint_splatter: ['#fff06e', '#ff46b9', '#1c0c2e', '#37d2f5', '#ffbedc'],
  emerald_forest: ['#b9ff82', '#1cc373', '#0e261a', '#e1af2d', '#73f591'],
  twilight_lavender: ['#f5e1ff', '#9b73f5', '#1a0c36', '#eb7da5', '#d7a5ff'],
  sky_gold: ['#fff8a5', '#5fd7ff', '#16183a', '#f5734b', '#e1f5b9'],
  supernova_rainbow: ['#fffa96', '#ff4bc3', '#1c082a', '#41e1ff', '#ffdcf0'],
  echo_violet: ['#f0dcff', '#a54bf5', '#1c0a34', '#4bcdf5', '#c887ff'],
  brass_chime: ['#fffaaf', '#f5a52a', '#30120e', '#4bd2eb', '#ffe673'],
  neon_amber: ['#fffca5', '#ff822d', '#2a0c1a', '#eb37af', '#ffd76e'],
  pop_coral: ['#ffe6b4', '#ff5273', '#2e0a20', '#41c3e1', '#ff918c'],
  confetti_pop: ['#fff078', '#ff55c3', '#1c0c2e', '#41dcb9', '#ffd2eb'],
  royal_gold: ['#fff8aa', '#eba01e', '#2c100e', '#7d28a5', '#ffe15f'],
  bubblegum_pop: ['#ffe1f8', '#ff4ebc', '#2e0a2c', '#4bdcf5', '#ff91e1'],
  emerald_gold: ['#d7ff82', '#23cd73', '#102416', '#f5b923', '#a5fa87'],
  antique_lace: ['#fffaf2', '#ebc3eb', '#301234', '#b978d7', '#ffebf5'],
  dali_gold: ['#fff29b', '#eb7841', '#2a0e18', '#7d2daf', '#ffc369'],
  velvet_plum: ['#f5c8ff', '#a52db9', '#20082a', '#5f197d', '#d773eb'],
  clockwork_coral: ['#ffe8af', '#f55573', '#2c0c1c', '#41afd7', '#ff9b87'],
  sunny_rose: ['#fff59b', '#ff69a5', '#2e0c22', '#f5912d', '#ffc391'],
  cosmic_magic: ['#ffeba5', '#b94bff', '#1c0a34', '#41ebd7', '#e19bff'],
  ultraviolet_cosmos: ['#d7f0ff', '#9141ff', '#140a34', '#f541b9', '#af91ff'],
  ruby_nectar: ['#ffe696', '#ff2d6e', '#30081c', '#c34119', '#ff917d'],
  carousel_red: ['#fff2dc', '#ff3a5c', '#2c0a1a', '#37c3eb', '#ff8791'],
  earthy_moss: ['#dcff9b', '#41b95f', '#162412', '#c37d2d', '#a5f087'],
  royal_velvet: ['#ffd7f8', '#b9239b', '#220626', '#6e1491', '#eb69d7'],
  electric_cyan: ['#e1ffff', '#23d7ff', '#0e183a', '#f541b9', '#73f5ff'],
  pastel_plum: ['#ffe8fa', '#c387eb', '#260e34', '#8755c3', '#ebaff5'],
  rose_gold: ['#fff2d7', '#f5879b', '#341020', '#c35573', '#ffb9af'],
  pastel_gold: ['#fffac8', '#ffc378', '#301224', '#af5591', '#ffe1a5'],
};

export const PALETTE_KEYS = Object.keys(WORD_PALETTES);
export const RAINBOW_CYCLE = ['#ff488a', '#ff9b2d', '#ffeb4b', '#55f291', '#46e1ff', '#b973ff'];

export const WORD_MAP = {
  strawberries: ['Cherry Bomb One', 'strawberry_ruby', 'bloom_pop', 1.38, 'gradient_v', 'strawberry'],
  cream: ['Modak', 'vanilla_cream', 'liquid_wave', 1.32, 'gradient_v', 'pearl'],
  peaches: ['Shrikhand', 'peach_blush', 'jelly_bounce', 1.34, 'gradient_v', 'peach'],
  tangerines: ['Chango', 'tangerine_zest', 'bloom_pop', 1.35, 'gradient_v', 'tangerine'],
  honey: ['Berkshire Swash', 'golden_honey', 'melt_drip', 1.32, 'gradient_v', 'nectar_drop'],
  apricots: ['Corben', 'apricot_rose', 'bloom_pop', 1.32, 'gradient_v', 'apricot'],
  sugar: ['Bagel Fat One', 'cotton_candy', 'jelly_bounce', 1.3, 'striped_candy', 'flower_mandala'],
  nectar: ['Rubik Bubbles', 'nectar_amber', 'melt_drip', 1.32, 'gradient_v', 'nectar_drop'],
  gleaming: ['Cinzel Decorative', 'prism_gold', 'sparkle_glow', 1.24, 'iridescent', 'sunburst'],
  golden: ['Ultra', 'molten_gold', 'sparkle_glow', 1.32, 'gradient_v', 'sunburst'],
  sunlight: ['Caprasimo', 'sunbeam_amber', 'bloom_pop', 1.3, 'gradient_h', 'sunburst'],
  beam: ['Monoton', 'electric_beam', 'prism_split', 1.28, 'gradient_h', 'sunburst'],
  bright: ['Righteous', 'neon_lemon', 'sparkle_glow', 1.26, 'gradient_v', 'sunburst'],
  light: ['Poiret One', 'halo_prism', 'sparkle_glow', 1.3, 'iridescent', 'pearl'],
  sunny: ['Titan One', 'solar_flare', 'jelly_bounce', 1.3, 'gradient_v', 'sunburst'],
  warm: ['Fraunces', 'sunset_coral', 'liquid_wave', 1.22, 'gradient_v', 'sunburst'],
  skies: ['Lobster', 'cerulean_dream', 'flight_soar', 1.28, 'gradient_v', 'butterfly'],
  sky: ['Pacifico', 'twilight_rose', 'flight_soar', 1.32, 'gradient_v', 'pearl'],
  summer: ['Freckle Face', 'tropic_magenta', 'jelly_bounce', 1.24, 'gradient_h', 'sunburst'],
  night: ['Cinzel Decorative', 'midnight_star', 'sparkle_glow', 1.3, 'gradient_v', 'flower_mandala'],
  dream: ['Berkshire Swash', 'lavender_dream', 'flight_soar', 1.34, 'iridescent', 'flower_mandala'],
  swimming: ['Oleo Script', 'lagoon_cyan', 'liquid_wave', 1.25, 'gradient_h', 'pearl'],
  stream: ['Style Script', 'aqua_ribbon', 'liquid_wave', 1.28, 'gradient_h', 'nectar_drop'],
  melting: ['Rubik Bubbles', 'magma_rose', 'melt_drip', 1.32, 'gradient_v', 'melting_clock'],
  colors: ['Fontdiner Swanky', 'rainbow_pop', 'per_letter_bounce', 1.36, 'rainbow_letters', 'butterfly'],
  flight: ['Yellowtail', 'sky_violet', 'flight_soar', 1.26, 'gradient_h', 'butterfly'],
  unfurl: ['Spirax', 'opalescent_rose', 'orbit_swirl', 1.28, 'gradient_v', 'flower_mandala'],
  swirling: ['Spirax', 'aqua_magenta', 'orbit_swirl', 1.3, 'gradient_h', 'flower_mandala'],
  pearl: ['Abril Fatface', 'nacre_pearl', 'sparkle_glow', 1.34, 'iridescent', 'pearl'],
  spinning: ['Fascinate Inline', 'psychedelic_teal', 'orbit_swirl', 1.28, 'striped_candy', 'earth_globe'],
  world: ['Bungee Shade', 'cosmic_earth', 'bloom_pop', 1.36, 'gradient_v', 'earth_globe'],
  wave: ['Oleo Script', 'ocean_teal', 'liquid_wave', 1.28, 'gradient_h', 'pearl'],
  uncurled: ['Mystery Quest', 'indigo_cyan', 'orbit_swirl', 1.26, 'gradient_v', 'flower_mandala'],
  floating: ['Yesteryear', 'cloud_pastel', 'flight_soar', 1.28, 'iridescent', 'butterfly'],
  breeze: ['Style Script', 'mint_lavender', 'flight_soar', 1.28, 'gradient_h', 'butterfly'],
  painting: ['Potta One', 'paint_splatter', 'per_letter_bounce', 1.28, 'rainbow_letters', 'flower_mandala'],
  trees: ['Henny Penny', 'emerald_forest', 'jelly_bounce', 1.3, 'gradient_v', 'painted_tree'],
  drifting: ['Pacifico', 'twilight_lavender', 'flight_soar', 1.26, 'gradient_h', 'painted_tree'],
  lifted: ['DynaPuff', 'sky_gold', 'flight_soar', 1.24, 'gradient_v', 'butterfly'],
  flow: ['Bangers', 'supernova_rainbow', 'bloom_pop', 1.46, 'rainbow_letters', 'flower_mandala'],
  echoes: ['Monoton', 'echo_violet', 'echo_trail', 1.3, 'gradient_v', 'chime_bell'],
  'chime-bells': ['Fascinate', 'brass_chime', 'chime_ring', 1.34, 'gradient_v', 'chime_bell'],
  glow: ['Limelight', 'neon_amber', 'sparkle_glow', 1.3, 'gradient_v', 'chime_bell'],
  watch: ['Erica One', 'pop_coral', 'bloom_pop', 1.24, 'gradient_v', 'sgt_pepper_horn'],
  laughter: ['Slackey', 'confetti_pop', 'per_letter_bounce', 1.32, 'rainbow_letters', 'sunburst'],
  rich: ['Abril Fatface', 'royal_gold', 'sparkle_glow', 1.22, 'gradient_v', 'nectar_drop'],
  funny: ['Chicle', 'bubblegum_pop', 'per_letter_bounce', 1.28, 'rainbow_letters', 'sunburst'],
  sweeter: ['Chewy', 'strawberry_ruby', 'jelly_bounce', 1.28, 'gradient_v', 'strawberry'],
  sweet: ['DynaPuff', 'cotton_candy', 'jelly_bounce', 1.24, 'gradient_v', 'peach'],
  money: ['Rammetto One', 'emerald_gold', 'jelly_bounce', 1.28, 'gradient_v', 'sgt_pepper_horn'],
  lace: ['Mystery Quest', 'antique_lace', 'sparkle_glow', 1.3, 'iridescent', 'flower_mandala'],
  time: ['Limelight', 'dali_gold', 'clock_warp', 1.34, 'gradient_v', 'melting_clock'],
  lost: ['Risque', 'velvet_plum', 'echo_trail', 1.22, 'gradient_v', 'melting_clock'],
  pace: ['Fascinate Inline', 'clockwork_coral', 'clock_warp', 1.24, 'striped_candy', 'melting_clock'],
  smiling: ['Chewy', 'sunny_rose', 'jelly_bounce', 1.26, 'gradient_h', 'sunburst'],
  face: ['Luckiest Guy', 'peach_blush', 'bloom_pop', 1.24, 'gradient_v', 'sunburst'],
  magic: ['Henny Penny', 'cosmic_magic', 'per_letter_bounce', 1.34, 'rainbow_letters', 'flower_mandala'],
  space: ['Bungee Shade', 'ultraviolet_cosmos', 'orbit_swirl', 1.32, 'gradient_v', 'earth_globe'],
  drops: ['Rubik Bubbles', 'ruby_nectar', 'melt_drip', 1.24, 'gradient_v', 'nectar_drop'],
  resound: ['Titan One', 'brass_chime', 'chime_ring', 1.3, 'gradient_h', 'chime_bell'],
  round: ['Chango', 'carousel_red', 'orbit_swirl', 1.24, 'striped_candy', 'earth_globe'],
  ground: ['Ultra', 'earthy_moss', 'bloom_pop', 1.24, 'gradient_v', 'painted_tree'],
  velvet: ['Abril Fatface', 'royal_velvet', 'liquid_wave', 1.34, 'gradient_v', 'flower_mandala'],
  sound: ['Bungee Shade', 'electric_cyan', 'chime_ring', 1.34, 'gradient_h', 'sgt_pepper_horn'],
  soft: ['Yesteryear', 'pastel_plum', 'liquid_wave', 1.18, 'iridescent', 'pearl'],
  slow: ['Fraunces', 'lavender_dream', 'echo_trail', 1.22, 'gradient_v', 'pearl'],
  tender: ['Corben', 'rose_gold', 'liquid_wave', 1.22, 'gradient_v', 'peach'],
  ease: ['Lobster', 'vanilla_cream', 'flight_soar', 1.26, 'iridescent', 'flower_mandala'],
  oh: ['Shrikhand', 'tangerine_zest', 'bloom_pop', 1.16, 'gradient_v', 'sgt_pepper_horn'],
  and: ['Poiret One', 'pastel_gold', 'liquid_wave', 0.78, 'gradient_h', null],
  in: ['Righteous', 'aqua_ribbon', 'bloom_pop', 0.78, 'gradient_v', null],
  a: ['Pacifico', 'vanilla_cream', 'jelly_bounce', 0.78, 'gradient_v', null],
  the: ['Fraunces', 'pastel_gold', 'liquid_wave', 0.78, 'gradient_v', null],
  down: ['Chicle', 'lagoon_cyan', 'melt_drip', 0.92, 'gradient_v', null],
  take: ['Luckiest Guy', 'neon_lemon', 'bloom_pop', 0.96, 'gradient_v', null],
  their: ['Style Script', 'sky_violet', 'flight_soar', 0.88, 'gradient_v', null],
  like: ['Yellowtail', 'opalescent_rose', 'liquid_wave', 0.9, 'gradient_v', null],
  every: ['Bagel Fat One', 'cosmic_earth', 'bloom_pop', 1.02, 'gradient_h', null],
  on: ['DynaPuff', 'mint_lavender', 'flight_soar', 0.8, 'gradient_v', null],
  all: ['Erica One', 'solar_flare', 'bloom_pop', 0.96, 'gradient_v', null],
  with: ['Berkshire Swash', 'rose_gold', 'liquid_wave', 0.84, 'gradient_v', null],
  where: ['Risque', 'brass_chime', 'chime_ring', 0.98, 'gradient_v', null],
  are: ['Modak', 'sunny_rose', 'jelly_bounce', 0.84, 'gradient_v', null],
  far: ['Poiret One', 'sunset_coral', 'flight_soar', 0.94, 'gradient_h', null],
  than: ['Slackey', 'emerald_gold', 'jelly_bounce', 0.88, 'gradient_v', null],
  has: ['Limelight', 'dali_gold', 'clock_warp', 0.88, 'gradient_v', null],
  its: ['Fascinate', 'clockwork_coral', 'clock_warp', 0.86, 'gradient_v', null],
  to: ['Chewy', 'peach_blush', 'bloom_pop', 0.8, 'gradient_v', null],
  this: ['Freckle Face', 'cosmic_magic', 'bloom_pop', 0.94, 'gradient_v', null],
  off: ['Bangers', 'tropic_magenta', 'flight_soar', 0.95, 'gradient_v', null],
  through: ['Henny Penny', 'emerald_forest', 'flight_soar', 0.98, 'gradient_h', null],
  go: ['Rammetto One', 'neon_lemon', 'bloom_pop', 1.06, 'gradient_v', 'earth_globe'],
  by: ['Cinzel Decorative', 'twilight_rose', 'echo_trail', 1.38, 'iridescent', 'flower_mandala'],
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
    const h = hashWord(clean || 'dream');
    style = [
      GOOGLE_FONTS[h % GOOGLE_FONTS.length][0],
      PALETTE_KEYS[h % PALETTE_KEYS.length],
      'bloom_pop', 1.12, 'gradient_v', 'flower_mandala',
    ];
  }
  if (stanzaIdx === 3) {
    const ov = {
      strawberries: ['Shrikhand', 'tropic_magenta', 'jelly_bounce', 1.4, 'gradient_v', 'strawberry'],
      peaches: ['Caprasimo', 'solar_flare', 'bloom_pop', 1.36, 'gradient_h', 'peach'],
      'chime-bells': ['Cinzel Decorative', 'electric_cyan', 'chime_ring', 1.36, 'iridescent', 'chime_bell'],
      flow: ['Shrikhand', 'supernova_rainbow', 'per_letter_bounce', 1.48, 'rainbow_letters', 'flower_mandala'],
    };
    if (ov[clean]) return ov[clean];
  } else if (stanzaIdx === 4) {
    const ov = {
      strawberries: ['Caprasimo', 'supernova_rainbow', 'bloom_pop', 1.44, 'rainbow_letters', 'strawberry'],
      peaches: ['Cherry Bomb One', 'magma_rose', 'per_letter_bounce', 1.38, 'gradient_v', 'peach'],
      cream: ['Bagel Fat One', 'halo_prism', 'liquid_wave', 1.36, 'iridescent', 'pearl'],
      flow: ['Bungee Shade', 'supernova_rainbow', 'chime_ring', 1.52, 'rainbow_letters', 'flower_mandala'],
    };
    if (ov[clean]) return ov[clean];
  } else if (stanzaIdx === 5) {
    const ov = {
      strawberries: ['Fraunces', 'rose_gold', 'flight_soar', 1.36, 'iridescent', 'strawberry'],
      peaches: ['Berkshire Swash', 'sunset_coral', 'flight_soar', 1.32, 'gradient_v', 'peach'],
      cream: ['Yesteryear', 'cloud_pastel', 'liquid_wave', 1.3, 'iridescent', 'pearl'],
    };
    if (ov[clean]) return ov[clean];
  }
  return style;
}

export function makeLut(stops) {
  const lut = new Uint8Array(256 * 3);
  const n = stops.length - 1;
  for (let i = 0; i < 256; i++) {
    const pos = (i / 255) * n;
    const idx = Math.min(Math.floor(pos), n - 1);
    const f = 0.5 - 0.5 * Math.cos((pos - idx) * Math.PI);
    lut[i * 3] = Math.round(stops[idx][0] * (1 - f) + stops[idx + 1][0] * f);
    lut[i * 3 + 1] = Math.round(stops[idx][1] * (1 - f) + stops[idx + 1][1] * f);
    lut[i * 3 + 2] = Math.round(stops[idx][2] * (1 - f) + stops[idx + 1][2] * f);
  }
  return lut;
}

export function buildActs(durationSec) {
  return [
    { name: 'Intro Overture', start: 0.0, end: 20.74, folds: 6, kaleido: 0.36, scale: 1.0, mode: 'curtains', accent: '#ffd26e',
      lut: makeLut([[18, 6, 34], [118, 16, 82], [242, 72, 136], [255, 198, 92], [55, 185, 225]]),
      sprites: ['strawberry', 'peach', 'vinyl_record', 'flower_mandala'] },
    { name: 'Verse 1A: Strawberry Stream', start: 20.74, end: 32.45, folds: 6, kaleido: 0.25, scale: 1.05, mode: 'sunrays', accent: '#ffe178',
      lut: makeLut([[14, 12, 52], [35, 105, 165], [58, 205, 210], [255, 110, 155], [255, 218, 105]]),
      sprites: ['strawberry', 'sunburst', 'pearl'] },
    { name: 'Verse 1B: Summer Flight', start: 32.45, end: 43.98, folds: 8, kaleido: 0.32, scale: 1.15, mode: 'stars', accent: '#ffa582',
      lut: makeLut([[24, 8, 56], [138, 30, 118], [245, 92, 118], [255, 175, 85], [120, 215, 255]]),
      sprites: ['peach', 'butterfly', 'sunburst'] },
    { name: 'Verse 1C: Swirling Pearl', start: 43.98, end: 55.50, folds: 8, kaleido: 0.44, scale: 1.25, mode: 'cosmos_rings', accent: '#78f5f0',
      lut: makeLut([[12, 14, 58], [62, 42, 175], [175, 72, 235], [65, 235, 230], [255, 195, 240]]),
      sprites: ['pearl', 'earth_globe', 'flower_mandala'] },
    { name: 'Chorus 1: Peaches & Chimes', start: 55.50, end: 77.94, folds: 10, kaleido: 0.52, scale: 1.35, mode: 'orchard_rays', accent: '#ffdc5f',
      lut: makeLut([[34, 8, 58], [205, 24, 125], [255, 128, 45], [255, 228, 85], [70, 225, 255]]),
      sprites: ['strawberry', 'peach', 'chime_bell', 'painted_tree', 'butterfly'] },
    { name: 'Solo 1: Kaleidoscope Trip', start: 77.94, end: 101.71, folds: 12, kaleido: 0.78, scale: 1.55, mode: 'checker_tunnel', accent: '#5ffae1',
      lut: makeLut([[20, 6, 48], [185, 25, 195], [255, 85, 70], [255, 235, 65], [45, 240, 215]]),
      sprites: ['psychedelic_eye', 'vinyl_record', 'chime_bell', 'sgt_pepper_horn', 'butterfly'] },
    { name: 'Verse 2A: Tangerine Honey', start: 101.71, end: 113.27, folds: 6, kaleido: 0.28, scale: 1.1, mode: 'honeycomb', accent: '#ffd74b',
      lut: makeLut([[46, 14, 18], [188, 58, 18], [252, 142, 24], [255, 225, 75], [255, 105, 155]]),
      sprites: ['tangerine', 'nectar_drop', 'sunburst'] },
    { name: 'Verse 2B: Apricots & Lace', start: 113.27, end: 124.81, folds: 8, kaleido: 0.38, scale: 1.15, mode: 'lace_mandala', accent: '#ffd7e1',
      lut: makeLut([[36, 12, 54], [150, 48, 138], [252, 132, 155], [255, 225, 185], [145, 215, 255]]),
      sprites: ['apricot', 'melting_clock', 'flower_mandala'] },
    { name: 'Verse 2C: Velvet Sound', start: 124.81, end: 135.60, folds: 10, kaleido: 0.46, scale: 1.3, mode: 'velvet_ripples', accent: '#e187ff',
      lut: makeLut([[18, 6, 48], [92, 20, 148], [195, 42, 165], [255, 140, 65], [95, 225, 245]]),
      sprites: ['nectar_drop', 'earth_globe', 'chime_bell'] },
    { name: 'Chorus 2: Technicolor Orchard', start: 135.60, end: 158.75, folds: 12, kaleido: 0.56, scale: 1.4, mode: 'orchard_rays', accent: '#ffeb6e',
      lut: makeLut([[28, 8, 58], [235, 32, 145], [255, 155, 35], [85, 245, 155], [65, 215, 255]]),
      sprites: ['strawberry', 'peach', 'chime_bell', 'painted_tree', 'butterfly'] },
    { name: 'Solo 2: Cosmic Acid Peak', start: 158.75, end: 182.16, folds: 16, kaleido: 0.85, scale: 1.65, mode: 'acid_prism', accent: '#b9ff69',
      lut: makeLut([[16, 4, 44], [215, 18, 175], [255, 95, 30], [145, 255, 75], [55, 235, 255]]),
      sprites: ['sgt_pepper_horn', 'psychedelic_eye', 'melting_clock', 'vinyl_record', 'flower_mandala'] },
    { name: 'Final Chorus: Rainbow Flood', start: 182.16, end: 205.43, folds: 12, kaleido: 0.62, scale: 1.45, mode: 'orchard_rays', accent: '#ffeb7d',
      lut: makeLut([[32, 8, 62], [245, 42, 150], [255, 175, 45], [95, 245, 175], [85, 215, 255]]),
      sprites: ['strawberry', 'peach', 'chime_bell', 'butterfly', 'flower_mandala'] },
    { name: 'Outro Verse: Drifting Sky', start: 205.43, end: 227.64, folds: 8, kaleido: 0.30, scale: 0.95, mode: 'twilight_clouds', accent: '#ffc3b9',
      lut: makeLut([[14, 10, 48], [65, 35, 138], [185, 85, 195], [255, 165, 155], [125, 220, 255]]),
      sprites: ['strawberry', 'peach', 'painted_tree', 'earth_globe'] },
    { name: 'Outro: Starlight Fade', start: 227.64, end: Math.max(durationSec + 2, 265), folds: 6, kaleido: 0.22, scale: 0.8, mode: 'twilight_clouds', accent: '#e1b9ff',
      lut: makeLut([[10, 6, 32], [48, 22, 105], [145, 58, 158], [245, 145, 155], [155, 215, 255]]),
      sprites: ['flower_mandala', 'pearl', 'butterfly'] },
  ];
}

const cPath = (cx, cy, r) => {
  const k = 0.55228475 * r;
  return `M ${cx},${cy - r} C ${cx + k},${cy - r} ${cx + r},${cy - k} ${cx + r},${cy} ` +
         `C ${cx + r},${cy + k} ${cx + k},${cy + r} ${cx},${cy + r} ` +
         `C ${cx - k},${cy + r} ${cx - r},${cy + k} ${cx - r},${cy} ` +
         `C ${cx - r},${cy - k} ${cx - k},${cy - r} ${cx},${cy - r} Z`;
};

const sunRaysPath = (() => {
  const pts = [];
  for (let i = 0; i < 24; i++) {
    const a = (i * Math.PI * 2) / 24;
    const r = i % 2 === 0 ? 45 : 28;
    pts.push(`${(50 + r * Math.cos(a)).toFixed(1)},${(50 + r * Math.sin(a)).toFixed(1)}`);
  }
  return `M ${pts.join(' L ')} Z`;
})();

export const SPRITE_SVG = {
  strawberry: [
    { d: 'M 50,24 C 77,19 88,43 77,67 C 69,85 56,92 50,94 C 44,92 31,85 23,67 C 12,43 23,19 50,24 Z', a: '#ff4882', b: '#af0a3a', sw: 3.2 },
    { d: 'M 50,26 C 39,13 24,15 21,25 C 33,28 43,27 50,26 Z', a: '#5ff078', b: '#148741', sw: 2.2 },
    { d: 'M 50,26 C 61,13 76,15 79,25 C 67,28 57,27 50,26 Z', a: '#6efa87', b: '#148741', sw: 2.2 },
    { d: 'M 50,26 C 43,12 57,12 50,26 Z', a: '#91ff96', b: '#23a54b', sw: 2.0 },
    { d: 'M 50,22 C 50,12 61,7 68,12 C 71,15 66,20 62,17', stroke: '#37b94b', sw: 3.0, open: true },
    ...[[38,44],[50,39],[62,44],[32,58],[44,56],[56,56],[68,58],[40,72],[53,72],[49,83]].map(([x, y]) => ({
      d: cPath(x, y, 2.1), a: '#fff078', b: '#f5b42d', stroke: '#5f1923', sw: 0.9,
    })),
    { d: 'M 31,37 C 35,29 43,30 41,38 C 39,45 29,44 31,37 Z', a: '#ffebf8', sw: 0, alpha: 0.65 },
  ],
  peach: [
    { d: 'M 50,28 C 72,20 88,36 84,60 C 80,81 62,91 50,88 C 38,91 20,81 16,60 C 12,36 28,20 50,28 Z', a: '#ffb96e', b: '#eb3e6c', sw: 3.2 },
    { d: 'M 50,28 C 46,43 47,63 50,86', stroke: '#a52346', sw: 2.2, open: true },
    { d: 'M 50,26 C 36,12 22,16 25,28 C 35,30 44,29 50,26 Z', a: '#69eb7d', b: '#199146', sw: 2.2 },
    { d: 'M 50,26 C 58,12 72,14 69,24 C 61,27 55,27 50,26 Z', a: '#7df587', b: '#1e9b4b', sw: 2.2 },
    { d: 'M 50,27 C 50,17 55,10 61,10', stroke: '#734123', sw: 2.8, open: true },
    { d: 'M 30,42 C 33,34 41,35 39,44 C 37,51 28,49 30,42 Z', a: '#fff5e1', sw: 0, alpha: 0.6 },
  ],
  tangerine: [
    { d: cPath(50, 54, 34), a: '#ffd241', b: '#f55c14', sw: 3.2 },
    { d: cPath(50, 54, 27), a: '#ffeb82', b: '#ff8c1c', stroke: '#fff5c8', sw: 1.8, alpha: 0.78 },
    ...Array.from({ length: 8 }, (_, k) => {
      const ang = (k * Math.PI) / 4;
      return { d: `M 50,54 L ${(50 + 27 * Math.cos(ang)).toFixed(1)},${(54 + 27 * Math.sin(ang)).toFixed(1)}`, stroke: '#fff2c3', sw: 1.8, open: true };
    }),
    { d: 'M 50,20 C 64,8 78,12 73,23 C 64,25 56,23 50,20 Z', a: '#5aeb6e', b: '#168c3c', sw: 2.2 },
    { d: cPath(38, 40, 5), a: '#fffceb', sw: 0, alpha: 0.62 },
  ],
  apricot: [
    { d: cPath(50, 54, 30), a: '#ffd782', b: '#f56e4b', sw: 3.0 },
    { d: 'M 50,26 C 45,42 46,64 50,82', stroke: '#b4412d', sw: 2.0, open: true },
    ...[0,1,2,3,4].map((k) => {
      const ang = (k * 2 * Math.PI) / 5 - Math.PI / 2;
      return { d: cPath(72 + 10 * Math.cos(ang), 26 + 10 * Math.sin(ang), 6.2), a: '#fff5fa', b: '#ffa5cd', sw: 1.6 };
    }),
    { d: cPath(72, 26, 4.5), a: '#ffe141', b: '#f59619', sw: 1.4 },
  ],
  chime_bell: [
    { d: cPath(50, 82, 8.5), a: '#fff08c', b: '#e18c14', sw: 2.5, tag: 'clapper' },
    { d: 'M 50,20 C 68,20 72,44 77,64 C 81,74 87,77 88,80 L 12,80 C 13,77 19,74 23,64 C 28,44 32,20 50,20 Z', a: '#fff591', b: '#da7d16', sw: 3.2 },
    { d: 'M 22,67 Q 50,74 78,67 L 80,73 Q 50,80 20,73 Z', a: '#55ebff', b: '#eb37af', sw: 1.8 },
    { d: 'M 50,20 C 38,8 26,14 34,23 C 41,25 46,23 50,20 Z', a: '#ff4ba5', b: '#af145f', sw: 2.2 },
    { d: 'M 50,20 C 62,8 74,14 66,23 C 59,25 54,23 50,20 Z', a: '#ff5fb9', b: '#af145f', sw: 2.2 },
    { d: cPath(50, 20, 5.5), a: '#ffe65a', b: '#dc8214', sw: 2.0 },
    { d: 'M 37,35 C 34,46 32,54 30,61', stroke: '#fffce1', sw: 2.8, alpha: 0.78, open: true },
  ],
  painted_tree: [
    { d: 'M 42,93 C 44,75 45,62 41,48 L 59,48 C 55,62 56,75 58,93 Z', a: '#af5fd2', b: '#58237d', sw: 3.0 },
    { d: cPath(32, 42, 20), a: '#50f0a5', b: '#0f9169', sw: 2.8 },
    { d: cPath(68, 42, 20), a: '#7df587', b: '#199b5f', sw: 2.8 },
    { d: cPath(50, 28, 24), a: '#afff73', b: '#1eaf7d', sw: 3.0 },
    { d: cPath(50, 26, 7.5), a: '#ff5fb9', b: '#b91978', sw: 1.8 },
    { d: cPath(32, 42, 7.5), a: '#ffdc50', b: '#f5781e', sw: 1.8 },
    { d: cPath(68, 42, 7.5), a: '#69ebff', b: '#2373eb', sw: 1.8 },
  ],
  butterfly: [
    { d: 'M 50,48 C 30,18 6,16 12,42 C 16,56 34,56 50,52 Z', a: '#ff6ed2', b: '#5f2de6', sw: 2.8, tag: 'wingL' },
    { d: 'M 50,48 C 70,18 94,16 88,42 C 84,56 66,56 50,52 Z', a: '#ff6ed2', b: '#5f2de6', sw: 2.8, tag: 'wingR' },
    { d: 'M 50,52 C 32,54 14,66 24,82 C 34,90 46,74 50,58 Z', a: '#5af5f0', b: '#2878eb', sw: 2.6, tag: 'wingL' },
    { d: 'M 50,52 C 68,54 86,66 76,82 C 66,90 54,74 50,58 Z', a: '#5af5f0', b: '#2878eb', sw: 2.6, tag: 'wingR' },
    { d: cPath(27, 37, 7.5), a: '#fff064', b: '#ff7332', sw: 1.8, tag: 'wingL' },
    { d: cPath(73, 37, 7.5), a: '#fff064', b: '#ff7332', sw: 1.8, tag: 'wingR' },
    { d: cPath(31, 69, 4.5), a: '#fff5b4', b: '#ff6ec3', sw: 1.4, tag: 'wingL' },
    { d: cPath(69, 69, 4.5), a: '#fff5b4', b: '#ff6ec3', sw: 1.4, tag: 'wingR' },
    { d: 'M 47,36 L 53,36 L 52,72 Q 50,76 48,72 Z', a: '#411955', b: '#190a28', sw: 1.8 },
    { d: 'M 49,36 C 44,24 37,20 33,24', sw: 2.0, open: true },
    { d: 'M 51,36 C 56,24 63,20 67,24', sw: 2.0, open: true },
  ],
  sunburst: [
    { d: sunRaysPath, a: '#ffe650', b: '#ff552d', sw: 2.6, tag: 'rays' },
    { d: cPath(50, 50, 22), a: '#fff89b', b: '#ffa523', sw: 2.8 },
    { d: cPath(43, 46, 2.5), a: '#1e0a26', sw: 0 },
    { d: cPath(57, 46, 2.5), a: '#1e0a26', sw: 0 },
    { d: 'M 42,55 Q 50,62 58,55', sw: 2.2, open: true },
  ],
  melting_clock: [
    { d: 'M 44,16 L 56,16 L 55,24 L 45,24 Z', a: '#ffdc5a', b: '#d2911e', sw: 2.2 },
    { d: cPath(50, 13, 5), a: '#ffeb78', b: '#dc961e', sw: 2.0 },
    { d: 'M 50,23 C 76,22 86,38 82,60 C 79,78 72,91 58,92 C 44,93 41,77 32,76 C 18,74 14,52 21,36 C 27,25 38,23 50,23 Z', a: '#ffe16e', b: '#dc782d', sw: 3.2 },
    { d: 'M 50,29 C 70,29 78,42 75,58 C 72,72 67,83 57,84 C 46,85 43,72 35,70 C 24,68 22,52 27,40 C 31,31 40,29 50,29 Z', a: '#fffaee', b: '#ebdcf5', sw: 2.2 },
    { d: 'M 50,52 Q 44,41 51,34', stroke: '#371455', sw: 2.8, open: true, tag: 'handH' },
    { d: 'M 50,52 Q 61,56 67,65', stroke: '#d2235f', sw: 2.6, open: true, tag: 'handM' },
    { d: cPath(50, 52, 3.2), a: '#1e0a26', sw: 0 },
  ],
  earth_globe: [
    { d: cPath(50, 50, 36), a: '#5ff0ff', b: '#195fe1', sw: 3.2 },
    { d: 'M 26,34 C 36,28 48,32 45,42 C 41,51 28,54 24,46 C 21,40 22,36 26,34 Z', a: '#78f87d', b: '#1eaf5f', sw: 1.8 },
    { d: 'M 54,30 C 66,27 77,36 74,48 C 70,56 59,54 55,46 C 51,39 50,32 54,30 Z', a: '#ff82cd', b: '#c33291', sw: 1.8 },
    { d: 'M 38,56 C 48,54 57,62 54,73 C 49,81 36,79 34,69 C 32,62 34,58 38,56 Z', a: '#ffe65f', b: '#eb8c23', sw: 1.8 },
    { d: 'M 18,50 Q 50,62 82,50', stroke: '#ffffff', sw: 1.6, alpha: 0.6, open: true },
    { d: cPath(36, 34, 6), a: '#ffffff', sw: 0, alpha: 0.45 },
  ],
  nectar_drop: [
    { d: 'M 50,12 C 62,32 82,52 80,70 C 78,86 64,92 50,92 C 36,92 22,86 20,70 C 18,52 38,32 50,12 Z', a: '#ffeb73', b: '#f55f23', sw: 3.0 },
    { d: 'M 36,56 C 34,68 41,78 48,79 C 40,73 39,63 36,56 Z', a: '#fffce1', sw: 0, alpha: 0.8 },
    { d: cPath(41, 44, 4.2), a: '#fffff0', sw: 0, alpha: 0.78 },
  ],
  pearl: [
    { d: cPath(50, 50, 33), a: '#fffaff', b: '#afcdfa', sw: 2.8 },
    { d: cPath(56, 58, 22), a: '#ffb9eb', b: '#9bf0eb', sw: 0, alpha: 0.42 },
    { d: cPath(37, 36, 9), a: '#ffffff', sw: 0, alpha: 0.9 },
    { d: 'M 74,20 L 76,27 L 83,29 L 76,31 L 74,38 L 72,31 L 65,29 L 72,27 Z', a: '#fffac8', sw: 1.2 },
  ],
  flower_mandala: [
    ...Array.from({ length: 8 }, (_, k) => {
      const ang = (k * Math.PI) / 4;
      const even = k % 2 === 0;
      return {
        d: cPath(50 + 25 * Math.cos(ang), 50 + 25 * Math.sin(ang), 14.5),
        a: even ? '#ff78d2' : '#6eebff',
        b: even ? '#cd197d' : '#3769eb',
        sw: 2.2, tag: 'petals',
      };
    }),
    { d: cPath(50, 50, 15), a: '#fff069', b: '#f5871e', sw: 2.6, tag: 'center' },
    { d: cPath(50, 50, 6.5), a: '#ff5a91', b: '#b91450', sw: 1.5, tag: 'center' },
  ],
  sgt_pepper_horn: [
    { d: 'M 14,52 C 30,52 44,48 58,38 C 67,31 74,22 77,17 L 88,68 C 80,65 69,61 58,59 C 44,56 30,57 14,57 Z', a: '#fff287', b: '#da8719', sw: 3.0 },
    { d: 'M 36,55 C 32,68 48,74 56,64 C 60,59 54,53 46,54', sw: 3.2, open: true },
    { d: cPath(83, 42, 6), a: '#ff6eb9', b: '#ffe15f', sw: 1.6, alpha: 0.88 },
  ],
  vinyl_record: [
    { d: cPath(50, 50, 41), a: '#352248', b: '#11061c', sw: 2.8, tag: 'disc' },
    { d: cPath(50, 50, 32), stroke: '#9b6bff', sw: 1.1, alpha: 0.5, tag: 'disc' },
    { d: cPath(50, 50, 24), stroke: '#5ff5f0', sw: 1.1, alpha: 0.5, tag: 'disc' },
    { d: cPath(50, 50, 15), a: '#ff4ba5', b: '#ffa533', sw: 2.0, tag: 'label' },
    { d: cPath(50, 50, 4.2), a: '#fff8e8', sw: 1.5, tag: 'label' },
  ],
  psychedelic_eye: [
    { d: 'M 10,50 Q 50,12 90,50 Q 50,88 10,50 Z', a: '#fff8ff', b: '#f5c8ff', sw: 3.0 },
    { d: cPath(50, 50, 19), a: '#46e1ff', b: '#b923ff', sw: 2.4, tag: 'iris' },
    { d: cPath(50, 50, 9), a: '#1e0a26', b: '#48083a', sw: 1.2, tag: 'iris' },
    { d: cPath(44, 44, 3.8), a: '#ffffff', sw: 0, alpha: 0.9, tag: 'iris' },
  ],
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
    const stroke = s.sw === 0 ? 'none' : (s.stroke || '#1e0a26');
    const op = s.alpha !== undefined ? ` fill-opacity="${s.alpha}" stroke-opacity="${s.alpha}"` : '';
    return `<path d="${s.d}" fill="${fill}" stroke="${stroke}" stroke-width="${s.sw ?? 2}" stroke-linecap="round" stroke-linejoin="round"${op}/>`;
  });
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="256" height="256">\n  <defs>${defs.join('')}</defs>\n  ${body.join('\n  ')}\n</svg>\n`;
}
"""

WORKER_JS = r"""import { parentPort, workerData } from 'node:worker_threads';
import { createCanvas, GlobalFonts, Path2D } from '@napi-rs/canvas';
import {
  WORD_PALETTES, RAINBOW_CYCLE, resolveWordStyle, buildActs, SPRITE_SVG,
} from './data.js';

const { W, H, fps, mapping, audioCurves, fontEntries } = workerData;

for (const [fam, fp] of fontEntries) {
  try { GlobalFonts.registerFromPath(fp, fam); } catch {}
}

const ACTS = buildActs(mapping.duration_sec);
const LINE_BY_IDX = new Map(mapping.lines.map((l) => [l.line_index, l]));
const SPRITE_PATHS = {};
for (const [name, list] of Object.entries(SPRITE_SVG)) {
  SPRITE_PATHS[name] = list.map((s) => ({ ...s, path: new Path2D(s.d) }));
}

const AMBIENT_PARTICLES = Array.from({ length: 120 }, (_, i) => {
  const s = (Math.sin(i * 12.9898 + 78.233) * 43758.5453) % 1;
  const r1 = s < 0 ? s + 1 : s;
  const r2 = (i * 0.6180339887) % 1;
  const r3 = ((i * 7 + 3) * 0.381966) % 1;
  return { x0: r1, y0: r2, speed: 0.04 + r3 * 0.08, size: 0.45 + r1 * 0.9, phase: r2 * Math.PI * 2, kind: i % 4 };
});

const canvas = createCanvas(W, H);
const ctx = canvas.getContext('2d');
const BW = Math.max(280, Math.round(W * 0.25));
const BH = Math.max(158, Math.round(H * 0.25));
const bgCanvas = createCanvas(BW, BH);
const bgCtx = bgCanvas.getContext('2d');
const bgImg = bgCtx.createImageData(BW, BH);

const bloomW = Math.max(160, Math.round(W / 6));
const bloomH = Math.max(90, Math.round(H / 6));
const bloomCanvas = createCanvas(bloomW, bloomH);
const bloomCtx = bloomCanvas.getContext('2d');

const wordCanvas = createCanvas(Math.max(1600, W), Math.max(480, Math.round(H * 0.55)));
const wctx = wordCanvas.getContext('2d');

const nPix = BW * BH;
const GX = new Float32Array(nPix);
const GY = new Float32Array(nPix);
const GR = new Float32Array(nPix);
const GA = new Float32Array(nPix);
const GLOG = new Float32Array(nPix);
const HALO = new Float32Array(nPix);

for (let y = 0; y < BH; y++) {
  const ny = (y / (BH - 1)) * 2 - 1;
  const fy = (y - BH * 0.5) / (BH * 0.25);
  for (let x = 0; x < BW; x++) {
    const idx = y * BW + x;
    const nx = ((x / (BW - 1)) * 2 - 1) * (W / H);
    const fx = (x - BW * 0.5) / (BW * 0.35);
    const r = Math.hypot(nx, ny) + 1e-4;
    GX[idx] = nx;
    GY[idx] = ny;
    GR[idx] = r;
    GA[idx] = Math.atan2(ny, nx);
    GLOG[idx] = Math.log(r + 0.14);
    HALO[idx] = 1 - 0.44 * Math.exp(-(fx * fx + fy * fy) * 1.5);
  }
}

const vigGrad = ctx.createRadialGradient(W * 0.5, H * 0.5, H * 0.22, W * 0.5, H * 0.5, Math.hypot(W, H) * 0.54);
vigGrad.addColorStop(0, 'rgba(0,0,0,0)');
vigGrad.addColorStop(0.68, 'rgba(8,2,16,0.16)');
vigGrad.addColorStop(1, 'rgba(6,1,12,0.58)');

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

function findActBlend(t, xfade = 2.0) {
  let idx = ACTS.length - 1;
  for (let i = 0; i < ACTS.length; i++) {
    if (t >= ACTS[i].start && t < ACTS[i].end) { idx = i; break; }
  }
  const cur = ACTS[idx];
  if (idx < ACTS.length - 1 && (cur.end - t) < xfade) {
    const raw = Math.max(0, Math.min(1, 1 - (cur.end - t) / xfade));
    return [cur, ACTS[idx + 1], 0.5 - 0.5 * Math.cos(raw * Math.PI)];
  }
  return [cur, cur, 0];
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

function renderPsychedelicBackdrop(t, actA, actB, blendAB, audio, lyricActive) {
  const folds = blendAB < 0.5 ? actA.folds : actB.folds;
  const kw = actA.kaleido * (1 - blendAB) + actB.kaleido * blendAB;
  const ps = actA.scale * (1 - blendAB) + actB.scale * blendAB;
  const mode = blendAB < 0.5 ? actA.mode : actB.mode;
  const sector = (Math.PI * 2) / Math.max(folds, 4);
  const halfSec = sector * 0.5;
  const rot = t * (0.26 + 0.12 * kw);
  const bSpeed = 2.3 + 0.6 * audio.beat;
  const data = bgImg.data;
  const lutA = actA.lut, lutB = actB.lut;
  const boostR = 1 + 0.16 * audio.beat, boostG = 1 + 0.10 * audio.beat, boostB = 1 + 0.18 * audio.beat;

  for (let i = 0; i < nPix; i++) {
    const x = GX[i], y = GY[i], r = GR[i], a = GA[i], lr = GLOG[i];
    const wx = x + 0.34 * Math.sin(y * 3.1 + t * 0.72) + 0.16 * Math.cos(r * 4.4 - t * 1.05);
    const wy = y + 0.34 * Math.cos(x * 2.9 - t * 0.65) + 0.16 * Math.sin(r * 3.9 + t * 0.92);
    const plasma = (
      Math.sin(wx * 2.6 * ps + t * 0.85) +
      Math.sin(wy * 2.9 * ps - t * 0.71) +
      Math.sin((wx + wy) * 2.2 * ps + t * 0.55) +
      0.8 * Math.sin(Math.hypot(wx, wy) * 4.3 - t * (1.35 + 0.25 * audio.bass))
    ) * 0.27 + 0.5;

    let ka = ((a + rot + Math.PI + 0.16 * Math.sin(r * 2.8 - t * 0.75)) % sector + sector) % sector;
    ka = Math.abs(ka - halfSec);
    const kx = r * Math.cos(ka), ky = r * Math.sin(ka);
    let kval = 0.5 + 0.26 * Math.sin(lr * 8.2 - t * bSpeed + Math.cos(ka * folds) * 1.8) + 0.24 * Math.cos(kx * 7.0 + ky * 6.2 - t * 1.55);

    if (mode === 'checker_tunnel') {
      const tz = 0.95 / (r + 0.08) - t * 2.5;
      const ta = a * (6 / Math.PI) + Math.sin(tz * 0.42) * 1.5 + t * 0.45;
      const chk = Math.sin(tz * 3.8) * Math.sin(ta * Math.PI);
      const tun = Math.max(0, Math.min(1, chk * 2.5 + 0.5)) * 0.68 + 0.32 * (0.5 + 0.5 * Math.sin(tz * 2 - t * 2));
      kval = kval * 0.38 + tun * 0.62;
    } else if (mode === 'acid_prism') {
      let zx = kx * 1.35, zy = ky * 1.35, trap = 10;
      const cx = 1.12 + 0.14 * Math.sin(t * 0.65), cy = 0.94 + 0.14 * Math.cos(t * 0.52);
      for (let it = 0; it < 4; it++) {
        const d2 = Math.max(zx * zx + zy * zy, 0.045);
        zx = Math.abs(zx) / d2 - cx;
        zy = Math.abs(zy) / d2 - cy;
        const l = Math.hypot(zx, zy);
        if (l < trap) trap = l;
      }
      kval = kval * 0.42 + Math.max(0, Math.min(1, 1 - trap * 0.55)) * 0.58;
    } else if (mode === 'lace_mandala') {
      const lace = Math.abs(Math.sin(r * 15 - t * 0.7 + Math.sin(a * 12 + t * 0.4)));
      kval = kval * 0.65 + Math.max(0, 1 - lace * 3.2) * 0.35;
    }

    const v = Math.max(0, Math.min(1, (1 - kw) * plasma + kw * kval + 0.08 * audio.beat * Math.sin(r * 6 - t * 4)));
    const li = Math.min(255, (v * 255) | 0) * 3;
    const hMul = lyricActive ? HALO[i] : 1;
    let rr = lutA[li], gg = lutA[li + 1], bb = lutA[li + 2];
    if (blendAB > 0.01) {
      rr = rr * (1 - blendAB) + lutB[li] * blendAB;
      gg = gg * (1 - blendAB) + lutB[li + 1] * blendAB;
      bb = bb * (1 - blendAB) + lutB[li + 2] * blendAB;
    }
    const p = i * 4;
    data[p] = Math.min(255, rr * hMul * boostR);
    data[p + 1] = Math.min(255, gg * hMul * boostG);
    data[p + 2] = Math.min(255, bb * hMul * boostB);
    data[p + 3] = 255;
  }

  bgCtx.putImageData(bgImg, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bgCanvas, 0, 0, W, H);
  drawBackdropOverlays(t, mode, actA.accent, audio);
}

function drawBackdropOverlays(t, style, accent, audio) {
  const cx = W * 0.5, cy = H * 0.5;
  ctx.save();
  if (style === 'sunrays' || style === 'orchard_rays' || style === 'curtains') {
    const cg = ctx.createConicGradient(t * (style === 'orchard_rays' ? 0.32 : 0.16), cx, style === 'sunrays' ? -H * 0.05 : cy);
    const n = style === 'orchard_rays' ? 16 : 12;
    for (let k = 0; k < n; k++) cg.addColorStop(k / n, k % 2 === 0 ? accent : 'rgba(0,0,0,0)');
    cg.addColorStop(1, accent);
    ctx.globalCompositeOperation = 'screen';
    ctx.globalAlpha = 0.13 + 0.08 * audio.beat;
    ctx.fillStyle = cg;
    ctx.fillRect(0, 0, W, H);
  } else if (style === 'cosmos_rings' || style === 'velvet_ripples' || style === 'acid_prism') {
    ctx.globalCompositeOperation = 'screen';
    ctx.globalAlpha = 0.24 + 0.14 * audio.bass;
    const maxR = Math.hypot(cx, cy);
    for (let k = 0; k < 8; k++) {
      const ph = (t * 0.35 + k / 8) % 1;
      const r = Math.max(12, ph * maxR);
      ctx.strokeStyle = RAINBOW_CYCLE[k % 6];
      ctx.lineWidth = Math.max(2, (H / 1080) * (3 + 5 * audio.beat));
      ctx.beginPath();
      if (style === 'acid_prism') {
        for (let s = 0; s < 6; s++) {
          const ang = t * 0.6 * (k % 2 ? -1 : 1) + (s * Math.PI) / 3;
          const px = cx + r * Math.cos(ang), py = cy + r * Math.sin(ang);
          s === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
        }
        ctx.closePath();
      } else {
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
      }
      ctx.stroke();
    }
  } else if (style === 'checker_tunnel') {
    ctx.globalCompositeOperation = 'screen';
    ctx.globalAlpha = 0.28 + 0.12 * audio.beat;
    ctx.strokeStyle = accent;
    for (let k = 0; k < 10; k++) {
      const ph = (t * 0.55 + k * 0.1) % 1;
      const r = Math.pow(ph, 1.35) * W * 0.65 + 18;
      ctx.lineWidth = Math.max(4, r * 0.05);
      for (let s = 0; s < 12; s++) {
        if ((s + k) % 2 === 0) continue;
        const a0 = t * (k % 2 === 0 ? 0.45 : -0.35) + (s * Math.PI * 2) / 12;
        ctx.beginPath();
        ctx.ellipse(cx, cy, r, r * 0.82, 0, a0, a0 + (Math.PI * 2) / 12 * 0.84);
        ctx.stroke();
      }
    }
  } else if (style === 'honeycomb') {
    ctx.globalCompositeOperation = 'screen';
    ctx.globalAlpha = 0.22 + 0.10 * audio.beat;
    ctx.strokeStyle = '#ffd24b';
    ctx.lineWidth = Math.max(1.8, H * 0.0025);
    const hr = Math.max(36, W * 0.052), dx = hr * 1.732, dy = hr * 1.5;
    const driftY = (t * 28) % (dy * 2);
    for (let row = -1; row <= Math.ceil(H / dy) + 2; row++) {
      for (let col = -1; col <= Math.ceil(W / dx) + 1; col++) {
        const hx = col * dx + (row % 2 ? dx * 0.5 : 0);
        const hy = row * dy + driftY - dy;
        ctx.beginPath();
        for (let s = 0; s < 6; s++) {
          const ang = Math.PI / 6 + (s * Math.PI) / 3;
          const px = hx + hr * 0.92 * Math.cos(ang), py = hy + hr * 0.92 * Math.sin(ang);
          s === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
        }
        ctx.closePath(); ctx.stroke();
      }
    }
  } else if (style === 'lace_mandala') {
    ctx.globalCompositeOperation = 'screen';
    ctx.globalAlpha = 0.18 + 0.08 * audio.high;
    ctx.strokeStyle = '#ffebf5';
    ctx.lineWidth = Math.max(1.5, H * 0.0022);
    for (let ring = 0; ring < 3; ring++) {
      const rb = H * (0.28 + ring * 0.14), nl = 12 + ring * 6;
      const rot = t * (ring % 2 === 0 ? 0.18 : -0.14);
      for (let k = 0; k < nl; k++) {
        const ang = rot + (k * Math.PI * 2) / nl;
        ctx.beginPath();
        ctx.arc(cx + rb * Math.cos(ang), cy + rb * Math.sin(ang), H * 0.048, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  } else if (style === 'stars' || style === 'twilight_clouds') {
    ctx.globalCompositeOperation = 'screen';
    for (let k = 0; k < 55; k++) {
      const sx = (((k * 0.6180339) % 1) * W + t * (8 + (k % 5) * 3)) % W;
      const sy = ((k * 0.381966) % 1) * H;
      const tw = 0.4 + 0.6 * Math.max(0, Math.sin(t * 2.5 + k * 1.7));
      const rad = (H / 1080) * (4 + 5 * tw + 4 * audio.high);
      ctx.globalAlpha = 0.32 * tw;
      ctx.strokeStyle = '#e6f5ff';
      ctx.lineWidth = Math.max(1.5, H * 0.0022);
      ctx.beginPath();
      ctx.moveTo(sx - rad, sy); ctx.lineTo(sx + rad, sy);
      ctx.moveTo(sx, sy - rad); ctx.lineTo(sx, sy + rad);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawSprite(name, cx, cy, sizePx, angleDeg, t, beat, opacity = 1, phase = 0) {
  const shapes = SPRITE_PATHS[name];
  if (!shapes || opacity <= 0.01) return;
  const sc = sizePx / 100;
  ctx.save();
  ctx.globalAlpha = Math.max(0, Math.min(1, opacity));
  ctx.translate(cx, cy);
  ctx.rotate((angleDeg * Math.PI) / 180);
  ctx.scale(sc, sc);

  const wingFlap = 0.42 + 0.58 * Math.abs(Math.cos(t * 7.8 + phase));
  const clapperAngle = Math.sin(t * 4.8 + phase) * 0.28;
  const eyeBlink = Math.pow(Math.max(0, Math.sin(t * 1.4 + phase)), 16);

  for (const s of shapes) {
    ctx.save();
    if (name === 'butterfly' && (s.tag === 'wingL' || s.tag === 'wingR')) ctx.scale(wingFlap, 1);
    else if (name === 'chime_bell' && s.tag === 'clapper') { ctx.translate(0, -30); ctx.rotate(clapperAngle); ctx.translate(0, 30); }
    else if (name === 'melting_clock' && (s.tag === 'handH' || s.tag === 'handM')) { ctx.translate(0, 2); ctx.rotate(s.tag === 'handH' ? t * 0.45 : t * 2.4); ctx.translate(0, -2); }
    else if ((name === 'flower_mandala' && s.tag === 'petals') || (name === 'sunburst' && s.tag === 'rays') || (name === 'vinyl_record' && s.tag === 'disc')) ctx.rotate(t * (name === 'vinyl_record' ? 2.4 : 0.75));
    else if (name === 'flower_mandala' && s.tag === 'center') ctx.rotate(-t * 1.1);
    else if (name === 'psychedelic_eye' && s.tag === 'iris') ctx.scale(1 + 0.08 * beat, Math.max(0.08, 1 - eyeBlink) * (1 + 0.08 * beat));

    ctx.translate(-50, -50);
    if (!s.open && s.a) {
      if (s.b) {
        const g = ctx.createRadialGradient(40, 38, 4, 50, 50, 52);
        g.addColorStop(0, s.a); g.addColorStop(1, s.b);
        ctx.fillStyle = g;
      } else {
        ctx.fillStyle = s.a;
      }
      ctx.save();
      if (s.alpha !== undefined) ctx.globalAlpha *= s.alpha;
      ctx.fill(s.path);
      ctx.restore();
    }
    if (s.sw > 0) {
      ctx.strokeStyle = s.stroke || '#1e0a26';
      ctx.lineWidth = s.sw;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.save();
      if (s.alpha !== undefined) ctx.globalAlpha *= s.alpha;
      ctx.stroke(s.path);
      ctx.restore();
    }
    ctx.restore();
  }

  if (name === 'sgt_pepper_horn') {
    for (let k = 0; k < 3; k++) {
      const p = (t * 0.9 + k * 0.33 + phase) % 1;
      ctx.save();
      ctx.globalAlpha *= (1 - p) * 0.9;
      ctx.fillStyle = RAINBOW_CYCLE[k % RAINBOW_CYCLE.length];
      ctx.font = 'bold 14px serif';
      ctx.fillText(k % 2 === 0 ? '♪' : '★', 38 + p * 26, -8 - p * 18 + Math.sin(p * 6) * 4);
      ctx.restore();
    }
  }
  ctx.restore();
}

function drawEqualizerMandala(t, audio) {
  ctx.save();
  ctx.translate(W * 0.5, H * 0.5);
  ctx.rotate(t * 0.18);
  ctx.globalCompositeOperation = 'screen';
  const baseR = H * 0.16;
  for (let i = 0; i < 24; i++) {
    const ang = (i / 24) * Math.PI * 2;
    const band = i % 3 === 0 ? audio.bass : (i % 3 === 1 ? audio.mid : audio.high);
    const len = baseR + H * (0.045 + 0.11 * band + 0.045 * audio.beat);
    ctx.save();
    ctx.rotate(ang);
    ctx.beginPath();
    ctx.moveTo(baseR * 0.65, 0);
    ctx.quadraticCurveTo((baseR + len) * 0.5, H * 0.022, len, 0);
    ctx.quadraticCurveTo((baseR + len) * 0.5, -H * 0.022, baseR * 0.65, 0);
    ctx.fillStyle = RAINBOW_CYCLE[i % 6];
    ctx.globalAlpha = 0.11 + 0.14 * audio.beat;
    ctx.fill();
    ctx.restore();
  }
  ctx.restore();
}

function drawParticles(t, audio, activeIdx, activePal) {
  ctx.save();
  ctx.globalCompositeOperation = 'screen';
  for (let i = 0; i < AMBIENT_PARTICLES.length; i++) {
    const p = AMBIENT_PARTICLES[i];
    const y = ((p.y0 - t * p.speed + 10) % 1) * H;
    const x = ((p.x0 + 0.03 * Math.sin(t * 1.1 + p.phase) + 10) % 1) * W;
    const tw = 0.4 + 0.6 * Math.abs(Math.sin(t * 2.4 + p.phase));
    const col = RAINBOW_CYCLE[i % 6];
    const sz = (H / 1080) * p.size * (9 + 6 * audio.high);
    ctx.globalAlpha = 0.25 + 0.42 * tw;
    ctx.fillStyle = col;
    if (p.kind === 0) {
      ctx.beginPath();
      ctx.moveTo(x - sz, y); ctx.lineTo(x + sz, y);
      ctx.moveTo(x, y - sz); ctx.lineTo(x, y + sz);
      ctx.strokeStyle = '#fff8dc';
      ctx.lineWidth = Math.max(1.2, sz * 0.18);
      ctx.stroke();
    } else if (p.kind === 1) {
      ctx.save(); ctx.translate(x, y); ctx.rotate(t * 1.5 + p.phase);
      ctx.beginPath(); ctx.ellipse(0, 0, sz * 0.75, sz * 0.35, 0, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    } else if (p.kind === 2) {
      ctx.beginPath(); ctx.arc(x, y, sz * 0.52, 0, Math.PI * 2);
      ctx.strokeStyle = col; ctx.lineWidth = Math.max(1, sz * 0.14); ctx.stroke();
    } else {
      ctx.font = `${Math.round(sz * 1.7)}px serif`;
      ctx.fillText(i % 2 === 0 ? '♪' : '♫', x, y);
    }
  }
  if (activeIdx >= 0) {
    for (let k = Math.max(0, activeIdx - 2); k <= activeIdx; k++) {
      const w = mapping.words[k];
      const age = t - w.start;
      if (age < 0 || age > 1.25) continue;
      const prog = age / 1.25, fade = (1 - prog) * (1 - prog);
      const count = k === activeIdx ? 16 : 8;
      for (let j = 0; j < count; j++) {
        const ang = (j / count) * Math.PI * 2 + k * 0.7;
        const dist = H * (0.06 + 0.34 * Math.pow(prog, 0.72));
        const px = W * 0.5 + Math.cos(ang) * dist * 1.45;
        const py = H * 0.5 + Math.sin(ang) * dist * 0.85 + prog * prog * H * 0.04;
        const r = (H / 1080) * (7 - 4 * prog);
        ctx.globalAlpha = fade * 0.78;
        ctx.fillStyle = k === activeIdx ? activePal[j % 2 === 0 ? 4 : 0] : RAINBOW_CYCLE[j % 6];
        ctx.beginPath(); ctx.arc(px, py, Math.max(1.5, r), 0, Math.PI * 2); ctx.fill();
      }
    }
  }
  ctx.restore();
}

function drawCurtainsAndCorners(t, act, beat) {
  if (act.mode === 'curtains' && t < 5.2) {
    const part = Math.min(1, Math.max(0, (t - 0.3) / 4.6));
    const ease = 1 - Math.pow(1 - part, 3);
    const cw = W * 0.52 * (1 - ease);
    if (cw > 3) {
      ctx.save();
      const gL = ctx.createLinearGradient(0, 0, cw, 0);
      gL.addColorStop(0, '#26063d'); gL.addColorStop(0.5, '#68125c'); gL.addColorStop(1, '#320846');
      ctx.fillStyle = gL;
      ctx.fillRect(0, 0, cw, H);
      ctx.fillRect(W - cw, 0, cw, H);
      ctx.strokeStyle = 'rgba(255, 210, 100, 0.85)';
      ctx.lineWidth = Math.max(3, H * 0.005);
      ctx.beginPath();
      ctx.moveTo(cw, 0); ctx.lineTo(cw, H);
      ctx.moveTo(W - cw, 0); ctx.lineTo(W - cw, H);
      ctx.stroke();
      ctx.restore();
    }
  }
  const padX = W * 0.062, padY = H * 0.095;
  const sc = H * (0.105 + 0.012 * beat);
  drawSprite('flower_mandala', padX, padY, sc, t * 18, t, beat, 0.76, 0);
  drawSprite('flower_mandala', W - padX, padY, sc, -t * 18, t, beat, 0.76, 1);
  drawSprite('flower_mandala', padX, H - padY, sc, -t * 18, t, beat, 0.76, 2);
  drawSprite('flower_mandala', W - padX, H - padY, sc, t * 18, t, beat, 0.76, 3);
}

function drawChoreographedSprites(act, t, audio, activeIcon, wordAge, flankOffset) {
  const isSolo = act.name.includes('Solo');
  const nAmb = isSolo ? 10 : 6;
  const baseSz = H * 0.175;
  for (let k = 0; k < nAmb; k++) {
    const sp = act.sprites[k % act.sprites.length];
    const side = k % 2 === 0 ? -1 : 1;
    const ot = t * (0.36 + 0.07 * (k % 3)) + k * 1.37;
    let cx, cy, sz;
    if (isSolo) {
      const ang = ot * (k % 2 === 0 ? 0.65 : -0.55) + (k * Math.PI * 2) / nAmb;
      cx = W * 0.5 + W * (0.21 + 0.18 * Math.sin(ot * 0.4 + k)) * Math.cos(ang);
      cy = H * 0.5 + H * (0.18 + 0.16 * Math.cos(ot * 0.35 + k)) * Math.sin(ang);
      sz = baseSz * (0.72 + 0.20 * Math.sin(ot + k) + 0.14 * audio.beat);
    } else {
      const lane = Math.floor(k / 2) / Math.max(1, Math.floor(nAmb / 2));
      cx = W * (0.5 + side * (0.31 + 0.10 * Math.sin(ot * 0.8 + k)));
      cy = H * (0.20 + 0.62 * ((lane + 0.15 * Math.sin(ot * 0.7)) % 1));
      sz = baseSz * (0.52 + 0.12 * Math.sin(ot * 1.2) + 0.10 * audio.beat);
    }
    const rot = sp === 'chime_bell' ? 22 * Math.sin(t * 4.2 + k) : (sp === 'painted_tree' ? 7 * Math.sin(t * 1.6 + k) : 14 * Math.sin(ot));
    drawSprite(sp, cx, cy, sz, rot, t, audio.beat, 0.86, k);
  }
  if (activeIcon && SPRITE_PATHS[activeIcon] && wordAge < 2.2) {
    const pop = Math.min(1, wordAge / 0.14);
    const fade = Math.max(0, 1 - Math.max(0, wordAge - 0.85) / 1.1);
    const ease = 1 + 0.18 * Math.sin(pop * Math.PI);
    const sz = H * 0.185 * ease * (0.85 + 0.15 * pop);
    const yb = H * 0.50 + Math.sin(t * 4.5) * H * 0.025;
    for (const side of [-1, 1]) {
      drawSprite(activeIcon, W * 0.5 + side * flankOffset, yb, sz, side * 12 * Math.sin(t * 5), t, audio.beat, 0.94 * fade, side + 2);
    }
  }
}

function fitFontPx(text, fontFam, desiredPx) {
  const maxW = W * 0.76;
  let sz = desiredPx;
  while (sz > 38) {
    ctx.font = `${Math.round(sz)}px "${fontFam}", Georgia, serif`;
    if (ctx.measureText(text).width <= maxW) return Math.round(sz);
    sz *= 0.88;
  }
  return 38;
}

function drawStyledGlyphText(targetCtx, text, x, y, fontStr, pal, fillMode, t, beat, strokeW, depthOff, boxW, boxH) {
  targetCtx.save();
  targetCtx.font = fontStr;
  targetCtx.textAlign = 'center';
  targetCtx.textBaseline = 'middle';
  targetCtx.lineJoin = 'round';
  targetCtx.lineCap = 'round';

  for (let s = 5; s >= 1; s--) {
    const d = (depthOff * s) / 5;
    targetCtx.lineWidth = strokeW;
    targetCtx.strokeStyle = s > 2 ? pal[3] : pal[2];
    targetCtx.fillStyle = s > 2 ? pal[3] : pal[2];
    targetCtx.strokeText(text, x + d, y + d);
    targetCtx.fillText(text, x + d, y + d);
  }

  targetCtx.shadowColor = pal[4];
  targetCtx.shadowBlur = boxH * (0.14 + 0.09 * beat);
  targetCtx.lineWidth = strokeW;
  targetCtx.strokeStyle = pal[2];
  targetCtx.strokeText(text, x, y);
  targetCtx.shadowBlur = 0;

  let fillStyle;
  if (fillMode === 'gradient_h') {
    fillStyle = targetCtx.createLinearGradient(x - boxW * 0.45, y, x + boxW * 0.45, y);
    fillStyle.addColorStop(0, pal[0]); fillStyle.addColorStop(0.55, pal[1]); fillStyle.addColorStop(1, pal[4]);
  } else if (fillMode === 'iridescent') {
    fillStyle = targetCtx.createLinearGradient(x - boxW * 0.4, y - boxH * 0.4, x + boxW * 0.4, y + boxH * 0.4);
    fillStyle.addColorStop(0, pal[0]);
    fillStyle.addColorStop(0.35 + 0.15 * Math.sin(t * 3), '#b9faff');
    fillStyle.addColorStop(0.7, '#ff91e1');
    fillStyle.addColorStop(1, pal[1]);
  } else if (fillMode === 'striped_candy') {
    fillStyle = targetCtx.createLinearGradient(x - boxW * 0.35, y - boxH * 0.35, x + boxW * 0.35, y + boxH * 0.35);
    for (let k = 0; k <= 6; k++) fillStyle.addColorStop(k / 6, (k + Math.floor(t * 4)) % 2 === 0 ? pal[0] : pal[1]);
  } else {
    fillStyle = targetCtx.createLinearGradient(x, y - boxH * 0.42, x, y + boxH * 0.42);
    fillStyle.addColorStop(0, pal[0]); fillStyle.addColorStop(1, pal[1]);
  }
  targetCtx.fillStyle = fillStyle;
  targetCtx.fillText(text, x, y);
  targetCtx.restore();
}

function drawIntroCard(t, beat) {
  if (t < 2.2 || t > 20.3) return;
  const fade = Math.min(1, (t - 2.2) / 2.2) * Math.min(1, Math.max(0, (20.1 - t) / 2.4));
  if (fade <= 0.02) return;
  drawSprite('flower_mandala', W * 0.5, H * 0.5, H * (0.45 + 0.04 * beat), t * 22, t, beat, 0.45 * fade);
  const bob = Math.sin(t * 2.1) * H * 0.012;
  const sc = 0.96 + 0.045 * beat;
  const lines = [
    ['Strawberries', 'Cherry Bomb One', H * 0.11, H * 0.37, WORD_PALETTES.strawberry_ruby, -2.2],
    ['&', 'Spirax', H * 0.075, H * 0.495, WORD_PALETTES.prism_gold, 6.0],
    ['Cream', 'Modak', H * 0.11, H * 0.625, WORD_PALETTES.vanilla_cream, 2.2],
  ];
  for (const [txt, fam, px, yPos, pal, tilt] of lines) {
    ctx.save();
    ctx.globalAlpha = fade;
    ctx.translate(W * 0.5, yPos + bob);
    ctx.rotate((tilt * Math.sin(t * 1.2) * Math.PI) / 180);
    ctx.scale(sc, sc);
    drawStyledGlyphText(ctx, txt, 0, 0, `${Math.round(px)}px "${fam}", serif`, pal, 'gradient_v', t, beat, Math.max(3, H * 0.005), H * 0.009, W * 0.6, px * 1.3);
    ctx.restore();
  }
}

function drawKineticLyrics(activeIdx, t, audio) {
  const wObj = mapping.words[activeIdx];
  const lnObj = LINE_BY_IDX.get(wObj.line_index);
  const lineWords = lnObj ? lnObj.words : [wObj];
  const stanzaIdx = lnObj ? lnObj.stanza_index : 1;
  const pos = wObj.word_in_line ?? 0;

  const wDur = Math.max(0.15, wObj.end - wObj.start);
  const age = t - wObj.start;
  const progress = Math.max(0, Math.min(1, age / wDur));
  const echoFade = t <= wObj.end ? 1 : Math.max(0, 1 - (t - wObj.end) / 0.9);
  if (echoFade <= 0.02) return;

  const [fontFam, palKey, motion, scaleMult, fillMode] = resolveWordStyle(wObj.word, stanzaIdx);
  const pal = WORD_PALETTES[palKey] || WORD_PALETTES.strawberry_ruby;
  const fontSize = fitFontPx(wObj.word, fontFam, H * 0.125 * scaleMult);
  const fontStr = `${fontSize}px "${fontFam}", Georgia, serif`;
  ctx.font = fontStr;
  const wordW = ctx.measureText(wObj.word).width;

  if (pos > 0) {
    const prevTxt = lineWords.slice(Math.max(0, pos - 3), pos).map((x) => x.word).join(' ');
    const rise = Math.min(1, age / 0.24);
    const py = H * (0.28 + 0.055 * (1 - rise));
    ctx.save();
    ctx.globalAlpha = 0.78 * echoFade;
    ctx.font = `${Math.round(H * 0.044)}px "Fraunces", Georgia, serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round';
    ctx.lineWidth = Math.max(3, H * 0.005); ctx.strokeStyle = '#1a082a';
    ctx.strokeText(prevTxt, W * 0.5, py);
    ctx.fillStyle = '#ffe1f0'; ctx.fillText(prevTxt, W * 0.5, py);
    ctx.restore();
  }

  if (pos < lineWords.length - 1 && t <= wObj.end) {
    const nextTxt = lineWords.slice(pos + 1, Math.min(lineWords.length, pos + 3)).map((x) => x.word).join(' ');
    ctx.save();
    ctx.globalAlpha = 0.52;
    ctx.font = `${Math.round(H * 0.036)}px "Poiret One", Georgia, serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round';
    ctx.lineWidth = Math.max(2, H * 0.004); ctx.strokeStyle = '#140624';
    ctx.strokeText(nextTxt, W * 0.5, H * 0.725);
    ctx.fillStyle = '#e1f0ff'; ctx.fillText(nextTxt, W * 0.5, H * 0.725);
    ctx.restore();
  } else if (pos === lineWords.length - 1 && t <= wObj.end) {
    drawSprite('flower_mandala', W * 0.5, H * 0.725, H * 0.082, t * 30, t, audio.beat, 0.7 * echoFade);
  }

  if (motion === 'chime_ring') {
    ctx.save();
    ctx.globalCompositeOperation = 'screen';
    for (let rk = 0; rk < 3; rk++) {
      const rp = (progress * 1.4 + rk * 0.33) % 1;
      ctx.globalAlpha = (1 - rp) * 0.65 * echoFade;
      ctx.strokeStyle = rk % 2 === 0 ? '#73f5ff' : '#ffe673';
      ctx.lineWidth = Math.max(2, (H / 1080) * 6 * (1 - rp));
      ctx.beginPath();
      ctx.ellipse(W * 0.5, H * 0.5, W * (0.14 + 0.25 * rp), H * (0.09 + 0.16 * rp), 0, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  } else if (motion === 'sparkle_glow') {
    ctx.save();
    ctx.globalCompositeOperation = 'screen';
    for (let sk = 0; sk < 8; sk++) {
      const sa = t * 2.4 + (sk * Math.PI) / 4;
      const gx = W * 0.5 + W * 0.26 * Math.cos(sa), gy = H * 0.5 + H * 0.14 * Math.sin(sa);
      const sr = (H / 1080) * (10 + 12 * Math.abs(Math.sin(t * 5.8 + sk)));
      ctx.globalAlpha = 0.85 * echoFade;
      ctx.strokeStyle = '#e6fcff'; ctx.lineWidth = Math.max(2, sr * 0.18);
      ctx.beginPath(); ctx.moveTo(gx - sr, gy); ctx.lineTo(gx + sr, gy); ctx.moveTo(gx, gy - sr); ctx.lineTo(gx, gy + sr); ctx.stroke();
    }
    ctx.restore();
  }

  let cx = W * 0.5, cy = H * 0.50;
  const popT = Math.min(1, age / 0.17);
  const popScale = 0.72 + 0.28 * popT + 0.11 * Math.sin(popT * Math.PI);
  let sx = popScale * (1 + 0.055 * audio.beat), sy = sx, angleDeg = 0;

  if (motion === 'jelly_bounce') {
    const sq = 0.09 * Math.sin(age * 16) * Math.exp(-age * 2.5);
    sx *= 1 + sq; sy *= 1 - sq;
    cy += H * 0.014 * Math.sin(progress * Math.PI * 2);
  } else if (motion === 'orbit_swirl') {
    cx += W * 0.018 * Math.sin(t * 3.8); cy += H * 0.018 * Math.cos(t * 3.8);
    angleDeg = 4.5 * Math.sin(t * 3.2);
  } else if (motion === 'flight_soar') {
    cx += W * 0.03 * (progress - 0.4); cy -= H * 0.025 * (progress - 0.3);
    angleDeg = -3 + 2.5 * Math.sin(t * 3);
  } else if (motion === 'chime_ring') {
    angleDeg = 2.8 * Math.sin(age * 26) * Math.exp(-age * 2.2);
  }

  const strokeW = Math.max(4, fontSize * 0.085);
  const depthOff = Math.max(5, fontSize * 0.075);

  if (motion === 'per_letter_bounce' || fillMode === 'rainbow_letters') {
    ctx.save();
    ctx.globalAlpha = echoFade;
    ctx.font = fontStr;
    const text = wObj.word, totalW = ctx.measureText(text).width;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (!ch.trim()) continue;
      const wBefore = ctx.measureText(text.slice(0, i)).width;
      const wUpTo = ctx.measureText(text.slice(0, i + 1)).width;
      const charCenterRel = -totalW * 0.5 + (wBefore + wUpTo) * 0.5;
      const gp = age * 11 - i * 0.65;
      const yOff = motion === 'per_letter_bounce' ? -H * 0.026 * Math.abs(Math.sin(Math.max(0, gp))) : Math.sin(t * 7 + i * 0.8) * H * 0.008;
      const gAng = motion === 'per_letter_bounce' ? 6 * Math.sin(gp * 0.9) : 0;
      const cA = RAINBOW_CYCLE[(i + Math.floor(t * 3)) % 6], cB = RAINBOW_CYCLE[(i + 2 + Math.floor(t * 3)) % 6];
      ctx.save();
      ctx.translate(cx + charCenterRel * sx, cy + yOff);
      ctx.rotate((gAng * Math.PI) / 180);
      ctx.scale(sx, sy);
      drawStyledGlyphText(ctx, ch, 0, 0, fontStr, ['#fff8f0', cB, pal[2], pal[3], cA], 'gradient_v', t, audio.beat, strokeW, depthOff, fontSize, fontSize * 1.2);
      ctx.restore();
    }
    ctx.restore();
    return;
  }

  if (motion === 'liquid_wave' || motion === 'melt_drip' || motion === 'clock_warp') {
    const pad = Math.ceil(fontSize * 0.65);
    const ow = Math.min(wordCanvas.width, Math.ceil(wordW + pad * 2));
    const oh = Math.min(wordCanvas.height, Math.ceil(fontSize * 1.4 + pad * 2));
    wctx.clearRect(0, 0, ow, oh);
    drawStyledGlyphText(wctx, wObj.word, ow * 0.5, oh * 0.5, fontStr, pal, fillMode, t, audio.beat, strokeW, depthOff, wordW, fontSize);

    ctx.save();
    ctx.globalAlpha = echoFade;
    ctx.translate(cx, cy);
    ctx.rotate((angleDeg * Math.PI) / 180);
    ctx.scale(sx, sy * (motion === 'melt_drip' ? 1 + 0.08 * progress : 1));
    const slice = 3;
    for (let syPos = 0; syPos < oh; syPos += slice) {
      const sh = Math.min(slice, oh - syPos), ny = (syPos / oh) * 2 - 1;
      let dx = 0, dy = 0;
      if (motion === 'liquid_wave') dx = H * 0.011 * (1 + 0.45 * audio.beat) * Math.sin(syPos * 0.045 - t * 7.5);
      else if (motion === 'melt_drip') { dx = H * 0.007 * Math.sin(syPos * 0.07 + t * 5.2) * (0.4 + 0.6 * progress); dy = Math.max(0, ny) * H * 0.014 * progress; }
      else { dx = H * 0.016 * ny * Math.sin(t * 2.8 + progress * 3.0); dy = H * 0.006 * Math.cos(syPos * 0.05 + t * 2.2); }
      ctx.drawImage(wordCanvas, 0, syPos, ow, sh, -ow * 0.5 + dx, -oh * 0.5 + syPos + dy, ow, sh);
    }
    ctx.restore();
    return;
  }

  ctx.save();
  if (motion === 'echo_trail') {
    for (let ek = 3; ek >= 1; ek--) {
      ctx.save();
      ctx.globalAlpha = 0.22 * (4 - ek) * 0.45 * echoFade;
      ctx.translate(cx + ek * W * 0.009, cy - ek * H * 0.009);
      ctx.scale(sx * (1 + ek * 0.07), sy * (1 + ek * 0.07));
      drawStyledGlyphText(ctx, wObj.word, 0, 0, fontStr, pal, fillMode, t, audio.beat, strokeW, depthOff, wordW, fontSize);
      ctx.restore();
    }
  } else if (motion === 'prism_split') {
    const split = W * 0.008 * Math.sin(t * 8) + W * 0.007 * audio.beat;
    for (const [dx, col] of [[-split, '#55f5ff'], [split, '#ff48c8']]) {
      ctx.save();
      ctx.globalAlpha = 0.45 * echoFade;
      ctx.translate(cx + dx, cy); ctx.scale(sx, sy);
      ctx.font = fontStr; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillStyle = col; ctx.fillText(wObj.word, 0, 0);
      ctx.restore();
    }
  }
  ctx.globalAlpha = echoFade;
  ctx.translate(cx, cy);
  ctx.rotate((angleDeg * Math.PI) / 180);
  ctx.scale(sx, sy);
  drawStyledGlyphText(ctx, wObj.word, 0, 0, fontStr, pal, fillMode, t, audio.beat, strokeW, depthOff, wordW, fontSize);
  ctx.restore();
}

export function renderFrameRGBA(frameIdx) {
  const t = frameIdx / fps;
  const audio = sampleAudio(t);
  const [actA, actB, blendAB] = findActBlend(t);
  const [activeIdx, wordAge] = findActiveWord(t);

  renderPsychedelicBackdrop(t, actA, actB, blendAB, audio, activeIdx >= 0);

  if (activeIdx >= 0) drawEqualizerMandala(t, audio);

  let activeIcon = null, activePal = WORD_PALETTES.strawberry_ruby, flankOffset = W * 0.34;
  if (activeIdx >= 0) {
    const wObj = mapping.words[activeIdx];
    const lnObj = LINE_BY_IDX.get(wObj.line_index);
    const st = resolveWordStyle(wObj.word, lnObj ? lnObj.stanza_index : 1);
    activePal = WORD_PALETTES[st[1]] || activePal;
    activeIcon = st[5];
    ctx.font = `${fitFontPx(wObj.word, st[0], H * 0.125 * st[3])}px "${st[0]}", Georgia, serif`;
    flankOffset = Math.max(W * 0.28, ctx.measureText(wObj.word).width * 0.54 + H * 0.12);
  }

  drawParticles(t, audio, activeIdx, activePal);
  drawChoreographedSprites(actA, t, audio, activeIcon, wordAge, flankOffset);
  drawCurtainsAndCorners(t, actA, audio.beat);
  if (t < 20.5) drawIntroCard(t, audio.beat);
  if (activeIdx >= 0) drawKineticLyrics(activeIdx, t, audio);

  bloomCtx.clearRect(0, 0, bloomW, bloomH);
  try { bloomCtx.filter = 'blur(7px) brightness(1.18)'; } catch {}
  bloomCtx.drawImage(canvas, 0, 0, bloomW, bloomH);
  try { bloomCtx.filter = 'none'; } catch {}

  ctx.save();
  ctx.globalCompositeOperation = 'screen';
  ctx.globalAlpha = 0.20 + 0.15 * audio.beat;
  ctx.drawImage(bloomCanvas, 0, 0, W, H);
  ctx.restore();

  ctx.fillStyle = vigGrad;
  ctx.fillRect(0, 0, W, H);

  let fade = 1;
  if (t < 1.0) fade = Math.max(0, t);
  else if (t > mapping.duration_sec - 4.5) fade = Math.max(0, (mapping.duration_sec - t) / 4.5);
  if (fade < 0.999) {
    ctx.fillStyle = `rgba(0,0,0,${(1 - fade).toFixed(4)})`;
    ctx.fillRect(0, 0, W, H);
  }

  return ctx.getImageData(0, 0, W, H).data;
}

if (parentPort) {
  parentPort.on('message', ({ frameIdx, still }) => {
    const rgba = renderFrameRGBA(frameIdx);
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
import { GOOGLE_FONTS, SPRITE_SVG, exportSpriteSvg } from './data.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const opts = {
    mapping: 'song_mapping.json',
    audio: 'song.mp3',
    output: 'strawberries_and_cream_mv.mp4',
    width: 1920,
    height: 1080,
    fps: 30,
    start: 0,
    duration: 0,
    preview: false,
    still: null,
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
      console.warn(`[Audio] Warning: FFT failed (${e.message}); using synthetic 102 BPM pulse.`);
    }
  }
  const rms = [], bass = [], mid = [], high = [], beat = [];
  for (let i = 0; i < nFrames; i++) {
    const ph = (i / fps) * (102 / 60) * Math.PI * 2;
    const bt = Math.pow(Math.max(0, Math.sin(ph)), 4);
    beat.push(bt); rms.push(0.45 + 0.25 * Math.sin(ph * 0.5) + 0.2 * bt);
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
  const ua = 'Mozilla/5.0 (Macintosh; U; Intel Mac OS X 10_6_8; de-at) AppleWebKit/533.21.1 (KHTML, like Gecko) Version/5.0.5 Safari/533.21.1';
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
  if (!audioPath) console.log(`[Audio] Note: '${opts.audio}' not found; rendering with synthetic rhythm.`);

  const mapping = loadNormalizedMapping(mappingPath);
  const audioCurves = await analyzeAudio(audioPath, mapping.duration_sec, opts.fps);
  const fontEntries = await ensureAllFonts(opts.fontsDir, opts.offline);

  const sharedData = { W: opts.width, H: opts.height, fps: opts.fps, mapping, audioCurves, fontEntries };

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
        os.path.join(project_dir, "worker.js"): WORKER_JS,
        os.path.join(project_dir, "render.mjs"): RENDER_MJS,
    }
    for path_out, content in files.items():
        with open(path_out, "w", encoding="utf-8", newline="\n") as f:
            f.write(content.lstrip("\n"))
    if os.name != "nt":
        os.chmod(os.path.join(project_dir, "render.mjs"), 0o755)
    print(f"[Builder] Generated pure Node.js project in '{os.path.abspath(project_dir)}'")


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
    p = argparse.ArgumentParser(description="Build & run the Pure Node.js (@napi-rs/canvas) Psychedelic Music Video Generator.")
    p.add_argument("--project-dir", default="psychedelic-mv", help="Target directory for the Node project")
    p.add_argument("--build-only", action="store_true", help="Only write files, do not install or run")
    p.add_argument("--mapping", default="song_mapping.json", help="Path to song_mapping.json")
    p.add_argument("--audio", default="song.mp3", help="Path to song.mp3")
    p.add_argument("--output", default="strawberries_and_cream_mv.mp4", help="Output MP4 (or PNG with --still)")
    p.add_argument("--width", type=int, default=0, help="Override width")
    p.add_argument("--height", type=int, default=0, help="Override height")
    p.add_argument("--fps", type=float, default=0, help="Override FPS")
    p.add_argument("--start", type=float, default=0.0, help="Start time (seconds)")
    p.add_argument("--duration", type=float, default=0.0, help="Clip duration (seconds)")
    p.add_argument("--preview", action="store_true", help="Fast 960x540 @ 24fps preview render")
    p.add_argument("--still", type=float, default=None, help="Render a single PNG frame at N seconds")
    p.add_argument("--workers", type=int, default=0, help="CPU worker threads count")
    p.add_argument("--offline", action="store_true", help="Skip downloading Google Fonts")
    p.add_argument("--fonts-dir", default="fonts", help="Folder to cache Google Fonts TTFs")
    p.add_argument("--export-svg", default=None, help="Export the 16 vector illustrations as .svg files")
    args = p.parse_args()

    write_project(args.project_dir)
    if args.build_only:
        print(f"[Builder] Done! Next:\n  cd {args.project_dir} && npm install && npm run preview")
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
    if args.offline: cmd.append("--offline")
    if args.export_svg: cmd += ["--export-svg", os.path.abspath(args.export_svg)]

    subprocess.run(cmd, cwd=args.project_dir, check=True)


if __name__ == "__main__":
    main()