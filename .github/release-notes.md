**Download:** `mayfly-windows-x64.exe` for Windows, `mayfly-linux-x64` for Linux. You don't need the source code files.

Add the file to your chess program (Cute Chess, Arena, En Croissant) as a UCI engine. It runs on every 64-bit Intel or AMD processor and picks the fastest code for it by itself. On Linux, run `chmod +x mayfly-linux-x64` first.

New since v1.0.1, tested in games of 1 second:

- A smarter search, a better trained network and fixes from a check of the whole code: about 120 Elo together, in 2,000 games against v1.0.1.
- A small second network that looks at which pieces are attacked and defended: about 8 Elo.
- Faster code on processors with AVX-512: about 22 Elo there.
- Mayfly can use Syzygy endgame tables, if you have them (`SyzygyPath`).
- One file for all processors instead of two, and a version for Linux.
- `mayfly bench` tests whether it works and how fast it is.

These numbers come from games against earlier versions of Mayfly, so they can't be added up. Against other engines the gain will be smaller.
