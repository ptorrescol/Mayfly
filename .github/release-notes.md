There are two downloads for Windows. Add one of them to your chess program (Cute Chess, Arena, En Croissant) as a UCI engine:

- **windows-x64**: the fastest one. Take this one first.
- **windows-x64-older-pcs**: for processors from before about 2013, or if the first one doesn't start. It plays the same, a little slower.

New since v1.0.0, tested in games of 1 second:

- A smarter search. It spends less time on unpromising moves and looks further ahead: about 285 Elo.
- The neural network knows where the kings are, and was trained on far more varied positions: about 18 and 16 Elo.
- Faster code that plays the same moves: about 41 Elo.

These numbers come from games against earlier versions of Mayfly, so they can't be added up. Against other engines the gain will be smaller.
