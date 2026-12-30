Download the file and add it to your chess program (Cute Chess, Arena, En Croissant) as a UCI engine. It runs on every 64-bit Windows PC and picks the fastest code for its processor by itself.

New since v1.0.0, tested in games of 1 second:

- A smarter search. It spends less time on unpromising moves and looks further ahead: about 285 Elo.
- The neural network knows where the kings are, and was trained on far more varied positions: about 18 and 16 Elo.
- Faster code that plays the same moves: about 41 Elo.

These numbers come from games against earlier versions of Mayfly, so they can't be added up. Against other engines the gain will be smaller.
