Mayfly Blitz is the version of Mayfly for longer games, made for 2 minutes per side plus 1 second per move.

**Download:** `mayfly-blitz-windows-x64.exe` for Windows, `mayfly-blitz-linux-x64` for Linux. You don't need the source code files.

Add the file to your chess program (Cute Chess, Arena, En Croissant) as a UCI engine. It runs on every 64-bit Intel or AMD processor and picks the fastest code for it by itself. Without AVX2 (mostly processors from before 2013) it is about ten times slower. On Linux, run `chmod +x mayfly-blitz-linux-x64` first.

What is different from the normal Mayfly:

- A new neural network that sees which pieces attack and protect each other, and has two small extra layers. It is 15 Elo stronger (± 11) than the one before it, in 500 games at 2 minutes + 1 second.
- It can use several cores (`Threads`).
- Search and use of time tuned for longer games, worth 8 Elo (± 7) and 8 Elo (± 10).
- `Hash` is 256 MB by default and the opening book is off, as rating lists ask for.
- `Move Overhead` keeps back more time for slow chess programs.
- It can use Syzygy endgame tables, if you have them (`SyzygyPath`).

In one-second games the [normal Mayfly](https://github.com/ptorrescol/Mayfly) is stronger, by 19 Elo (± 14).
