# AOTR Macro: Outskirts Skirmish

This branch is the page of the **Outskirts Skirmish** macro for **Attack on Titan Revolution** on Roblox (Windows). For Shiganshina Breach go to the branch [`shiganshina-breach`](https://github.com/zenexxy/macro/tree/shiganshina-breach).

Both macros are one program: they share the fight, the window, the menus and the updates. So the code is the same on every branch, and only this page is different. Updates always come from [`main`](https://github.com/zenexxy/macro).

It only looks at the screen and presses keys and moves the mouse, the way you would. It does not read or change Roblox's memory. Macros can still be against the rules of Roblox or of the game, so you use it at your own risk.

## What it does on Outskirts

1. It turns towards the same mountains every time, so that the route always starts in the same direction.
2. It boosts across the map so that the titans follow. You choose the route on the page **Fight**, see below.
3. It looks straight down and does two double backflips.
4. It fights from above the pile: a spear or a skill, pull in, backflip, and again. When nobody is left below and the bar is not full yet, it brings more titans.
5. When the shift bar is full enough (90 % unless you change it) it transforms and finishes the rest as the Colossal titan.
6. It presses RETRY and starts over. A mission that is not done after 4 minutes is restarted.

To use it: page **Fight**, choose **Outskirts Skirmish**, and set up the first mission in the game with the map Outskirts and the mode Skirmish.

## Routes

| Route | What it does |
| --- | --- |
| **Left, end right** | The usual one. Five boosts: left, then across the map, ending right of the middle. |
| **Left, end middle** | The same, but the last boost goes back to the left, so that it ends about in the middle. |
| **Straight, 5 boosts** | Five boosts straight ahead. |
| **Straight, 4 boosts** | Four boosts straight ahead, the shortest one. |

## Where to find it in the code

| What | Where |
| --- | --- |
| Its settings, also the routes (`routes`) | `defaults.json`, under `macros`, `Outskirts Skirmish` |
| Finding the direction by the mountains | `aotr/compass.py`, `aotr/compass_outskirts.png`, `aotr/compass_outskirts_2.png` |
| The boosts and the backflips | `aotr/combat.py`: `_route`, `_flips_up` |
| Bringing more titans | `aotr/combat.py`: `_fetch` |
| The fight, for both macros | `aotr/combat.py`: `_open_field`, `_titan_form` |

## Install (once)

1. Install **Python 3.11 or newer** from [python.org](https://www.python.org/downloads/) and tick **Add to PATH**.
2. Install **Tesseract**, which reads the text on the screen. Open cmd and run `winget install UB-Mannheim.TesseractOCR`.
3. On this page press **Code**, then **Download ZIP**, and unpack it into a folder of its own.
4. Open cmd in that folder and run `py -m pip install -r requirements.txt`.
5. Double-click **AOTR Macro.exe**. It only opens the macro with Python. If Windows or your antivirus blocks it, open cmd in that folder and run `py gui.py`, which does the same.

For the desktop, right-click it and make a shortcut. The file itself has to stay in the folder.

## Before you start

- In the game: **Hook Assist, Lock On and Nape Assist on**, transformation on slot 1, thunder spears.
- Leave Roblox full screen or maximised, and don't cover it. Any screen size, shape and Windows display scaling is fine: when it starts, the macro looks how big Roblox is and where the game draws its bars and buttons there. It never changes the Roblox window.
- Set up the first mission yourself (map, mode, difficulty, modifiers). The macro takes over once you are in the mission. Or turn on **Set up the first mission too** on the page **Mission** and press START in the lobby.

## The window

The pages are on the left, and the status and the button START / STOP stay in sight on all of them. Every change is saved right away.

- **START** (or **F6** in the game) starts. **STOP** (the same button) or **F12** stops at once and lets go of every key. It pauses by itself when Roblox is not in front. You can choose other keys in the settings.
- **Overlay**: while it runs, a strip at the top of the game shows what the macro is doing, the runtime, how many missions were completed and failed, and what they gave: gold, scrolls, fragments, mythical and legendary perks and gems, counted since START. A `+` means that something could not be read, so it is at least that much, and `~` that it is about that much. Clicks go through it.
- **Home**: the status, what the missions gave since START, and a short list of what happened.
- **Fight**: which macro, which route it flies to gather the titans (Outskirts Skirmish), which skills in which order, from which range each skill of the combo is used (click on the range below its number), and at how much percent it transforms. **Close** goes down until it is right above the titans first (for skills that hit around you), **Medium** comes a bit closer when it is high up, **Long** uses the skill from high up too.
- **Mission**: the difficulty and the modifiers. The macro sets them on its way through the menu. When you change them, it leaves to the menu after the mission that is running and starts the new one. **Choose the modifiers** off: they stay as they are in the game. On: exactly the chosen ones are on, all others off. The fight is made for missions without modifiers, so watch the first runs when you turn some on. With **No Skills** it can't win, because it fights with skills.
- **Discord**: paste the link of a Discord webhook, and after every run it sends what you got and how long the macro has been running. Keep that link to yourself: whoever has it can post in your channel. **Send logs** puts the settings, the newest logs and pictures of the Roblox window into one file (under 10 MB) and sends it there, so everybody in that channel can open it.
- **Settings**: the keys for start and stop, the overlay (**Status over the game**), after how many missions it stops, at which retry it leaves to the menu instead and starts the mission again from there (rejoining, or STOP and START within 30 minutes, does not start the count over), and **updates**.

When Roblox loses the connection it presses Reconnect, selects slot A and goes back into the same mission
(another slot: `rejoin_slot` in config.json).
A mission that is not done in time (Outskirts 4 minutes, Breach 6) is restarted: it closes Roblox, opens the game again and goes the
same way (Settings > Restart after). On Outskirts it does so after 3 minutes already when the thunder spears ran out before the titan form
(`restart_no_spears_seconds` in config.json, 0 = off).
With an injury (more damage taken, slower health) there is a HEAL button below the end panel: it heals that for a bit of gold and
then goes on. To leave injuries alone, set `heal` to `false` in config.json.

## Updates

**Settings > Check for updates.** When there is a new version, the button changes to **Update to ...**. Press it again: the macro gets the new version, keeps your settings and opens again. The version before is kept in the folder `backup`.

## When something goes wrong

Press **Open logs** in the settings, or **Discord > Send logs** to get them as one file in Discord. Every run has its own log there, with pictures of the moments when it got stuck. Turn on **Save debug pictures** for more of them; leave it off on a slow PC. The settings of the macro itself are in `config.json`, with a comment for each. To start again with the original ones, delete `config.json`.
