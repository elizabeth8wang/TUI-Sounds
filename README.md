# TUI Sounds

Sounds and a playable prototype for **Tui**, a pair of wearable shoes that turn kids' movement into sound. It's built so two kids (ages 7 to 8) can make up worlds and songs together by moving.

## Song mode board

`index.html` is the interactive prototype. Open it in a browser (or turn on GitHub Pages for this repo) and click anywhere to start the audio.

- **Sound board tab:** buttons for each player's moves (sway, step, foot up, jump, spin, pose, tap) plus "touch shoes" to swap instruments.
- **Stick figures tab:** drag a figure's foot up, use the action buttons, or type a command like "raise your left leg" or "dancer's pose and spin". Each figure shows a live readout of the sensors it would trigger.
- **The song:** swaying starts a soft melody that gets louder for 8 seconds. Every further 8 seconds of swaying adds a layer: hi-hat, bass, snare, then chords. A player's first new move plays a big sound, and repeating a move plays the next note. Both players tapping 5 times resets the song.
- **Live debug timeline:** every trigger is logged with its time, player, sensor reading, event and sound. "Copy log (CSV)" exports it.
- **Play example session** runs a 55-second, two-player walkthrough.
- **Snap to beat** (off by default) makes player sounds wait for the next 16th note so they always land in time.

Player A starts on piano and Player B on guitar. Keyboard: Player A `Q W E R T Y U`, Player B `A S D F G H J`, space = touch shoes.

The board's sounds are synthesized in the browser as stand-ins for Cass's demo song parts (key of C, 96 BPM, chords F, C, G).

## Sounds, named by movement

Every file is named after the movement that triggers it.

| Folder | World | Movements |
|---|---|---|
| `sounds/1_ambiguous` | Ambiguous sounds (no theme) | step, jump, take-off, feet-up, kick |
| `sounds/2_jungle` | Jungle | step, jump, feet-up, point-toes, take-off |
| `sounds/3_music` | Music | step (kid A notes 1 to 5, kid B notes 1 to 6), jump, touch-feet, stand-together_start-beat |
| `sounds/4_superpowers` | Superpowers | step, tiptoe, jump, small-hop, run, take-off, kick, feet-up, swing-feet, point-toes, touch-feet, hold-a-pose |
| `sounds/5_ocean` | Underwater | step, jump, run, kick, feet-up, swing-feet, hold-a-pose, touch-feet |

- Each folder's `more_sounds/` has the variations, loops and extra layers for that world (for example rain loops, run loops, alternate steps).
- `sounds/demos/` has full listen-only demos, including `song_mode_demo.wav` (the song mode walkthrough).
- `sounds/SOUNDBOARD_README.txt` maps each sound to a shape for the Wizard-of-Oz soundboard test.

All notes are in the same scale, so any combination sounds good together.

## Source

`source/` has the Python scripts (numpy and scipy) that generate every sound. `jungle_lib.py` is the shared synthesis library, and `sensor_engine.py` simulates the shoe sensors (heel and ball pressure, accelerometer, gyro, distance) to render the sensor demos. The scripts still point at the folders they were written in, so update the paths before running them.

## Hardware (per shoe)

Seeed XIAO ESP32-C6, MPU-6050 (accelerometer + gyro), VL53L1X time-of-flight sensor, 2× FSR402 (heel and ball of foot), and a capacitive pad on the inside of the shoe for touching shoes.

All sounds were synthesized for this project, except the snow-crunch sounds in `1_ambiguous` (step, jump, tiptoe, landing and the running crunches), which are made from "Footsteps, Snow, A.wav" by InspectorJ (www.jshaw.co.uk) of Freesound.org, licensed CC BY 4.0.
