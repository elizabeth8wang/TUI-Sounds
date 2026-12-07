# TUI Sounds

Sounds and a playable prototype for **Tui** song mode: wearable shoes that let two kids (ages 7 to 8) build a song together by moving. Swaying grows the song, new moves add notes, and touching shoes swaps instruments.

## Song mode board

`index.html` is the interactive prototype (`kick.wav` next to it is the kick sound it plays). Open it in a browser (or through GitHub Pages) and click anywhere to start the audio.

- **Sound board tab:** buttons for each player's moves (sway, step, foot height, jump, spin, pose, tap, kick, swing with a speed slider, a spin turn slider from left to right, and a slide slider with slide back/forward buttons) plus "touch shoes" to swap instruments.
- **Foot height slider** for each player: past 10% single notes start. Both pitch and speed follow the height right away (20% ≈ 1 note/s, 50% ≈ 3.6/s, 75% ≈ 7/s), so raising the foot climbs and speeds up and lowering it steps down and slows; all the way up holds one top note. Below 5% (or if the foot drops suddenly) the notes glide down, space out and stop on a low C. Holding E / D does the same at 60%.
- **Stick figures tab:** drag a figure's foot up (higher = faster climb), try "Leg higher and higher", use the action buttons, or type a command like "raise your left leg" or "dancer's pose and spin". Each figure shows the sensors it would trigger.
- **Live debug timeline:** every trigger is logged with its time, player, sensor reading, event and sound. "Copy log (CSV)" exports it.
- **Play example session** runs a 55-second, two-player walkthrough.
- **Snap to beat** (off by default) makes player sounds wait for the next 16th note.

Keyboard: Player A `Q W E R T Y U I`, Player B `A S D F G H J K`, space = touch shoes.

## How the song works

- **Sway:** the melody hook starts softly and gets louder for 8 seconds. Every further 8 seconds of swaying adds a layer: offbeat hi-hats, kick + bass (four on the floor), clap, chord stabs. Stopping fades the music to silence; swaying again brings it back with the layers kept.
- **First new move:** a big sound (the move's sound plus the crash). Repeating a move plays its next note or chord.
- **Leg up and down:** single notes on the player's instrument (no chord). The higher the foot, the higher and faster the notes; lowering it steps them back down and spaces them out until they stop on a low C. All the way up holds one top note. The longer the foot stays up, the more a low C swells underneath (C2, then + C3, then + G2).
- **Touch shoes:** Player A (piano) and Player B (guitar) swap instruments.
- **Swing (leg up):** swinging the raised leg back and forth sweeps its notes, up on the forward swing and down on the back swing, faster and louder the faster it swings.
- **Pose:** a held note rings. Spin during the pose = crescendo. Jump during the pose = "doom doom" bass.
- **Reset:** every player taps 5 times.

The song is a 120 BPM dance groove in the key of C (chords F, C, G), so any sound fits with any other.

## Sounds

| Folder | What's in it |
|---|---|
| `sounds/1_song-layers` | The background song as five 8-second loops (4 bars at 120 BPM) that line up and stack: `1_melody-hook`, `2_hi-hats`, `3_kick-and-bass`, `4_clap`, `5_chord-stabs`. Start them together and turn each one up as it joins. |
| `sounds/2_player-piano` | Every player move on piano (see below). |
| `sounds/3_player-guitar` | The same moves on guitar. |
| `sounds/4_shared` | `kick.wav` (both players' kick), `first-new-move_crash` (play on top of a move the first time), `foot-up_build_swell` (9 s, plays with the climb) and `foot-up_top_hold-loop` (plays under the held note), `touch-shoes_swap`, `pose_plus-jump_doom-doom`, `reset_everyone-agreed`. |
| `sounds/demos` | `song_mode_demo.wav` (the 55-second walkthrough) and `leg-up_climb.wav` (just the leg-up climb to the held top note). |

Player files (same names in the piano and guitar folders):

| Move | Files | How to play them |
|---|---|---|
| Step | `step_note-1-C` to `step_note-5-B` | Next number on each step, then back to 1 |
| Tap | `tap_note-1-C` to `tap_note-5-B` | A small step: the next note in the same order as steps, about 4 dB softer |
| Foot up | `foot-up_build_climb` (9 s), then `foot-up_top_held-note` | Start the climb as soon as the foot lifts (single notes, no chord); play the held note once it reaches the top; fade out when the foot comes down |
| Foot down | `foot-down_descent-from-high`, `foot-down_descent-from-middle` | Notes step back down and space out, ending on one low C; pick by how high the foot was |
| Swing (leg up) | `swing_sweep-up` (forward), `swing_sweep-down` (back), `swing_fast-example` | Each swing is a quick run of notes around the foot's height: forward runs up, back runs down; faster swings = faster, louder runs. On guitar it's a strum |
| Jump | `jump_hit-1-G`, `-2-C`, `-3-F` | Next hit each time |
| Spin right | `spin_right-80deg_4-notes-up`, `spin_right-180deg_9-notes-up` | One C-major scale note up per 20° turned; carries on from where the last spin ended |
| Spin left | `spin_left-80deg_4-notes-down`, `spin_left-180deg_9-notes-down` | One scale note down per 20° turned |
| Slide forward | `slide_forward_glide-up-3-notes` | One held note bends up the scale, then settles in tune |
| Slide back | `slide_back_glide-down-3-notes` | One held note bends down, then settles |
| Kick | `4_shared/kick.wav` (the team's kick sound) | Same big kick for both players, every time |
| Pose | `pose_ring-loop` | Loop while the pose is held |
| Spin during pose | `pose_plus-spin_crescendo` | Once, over the ring |

## Source

- `source/make_song_sounds.py` regenerates every file in `sounds/` except the demo (Python with numpy and scipy).
- `source/make_song_demo.py` renders `sounds/demos/song_mode_demo.wav`.

## Archive

`archive/song-mode-v1-96bpm/` has the first, slower (96 BPM) version of the song. `archive/` also holds the earlier sound directions we tested before song mode (ambiguous sounds, jungle, music, superpowers and underwater), each named by movement, plus the scripts that made them. The snow-crunch sounds in `archive/sounds/1_ambiguous` are made from "Footsteps, Snow, A.wav" by InspectorJ (www.jshaw.co.uk) of Freesound.org, licensed CC BY 4.0. Everything else was synthesized for this project.

## Hardware (per shoe)

Seeed XIAO ESP32-C6, MPU-6050 (accelerometer + gyro), VL53L1X time-of-flight sensor, 2× FSR402 (heel and ball of foot), and a capacitive pad on the inside of the shoe for touching shoes.
