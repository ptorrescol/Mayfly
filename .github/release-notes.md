Download the exe below and add it to your chess program (Cute Chess, Arena, En Croissant) as a UCI engine.

New since v0.2.1:

- Mayfly judges positions with its own neural network, trained from scratch for it on 182 million positions. This is by far its biggest step: about 420 Elo in games of 1 second.
- It searches almost twice as many positions per second as the first version with the network.
- It remembers which quiet moves worked after the last two moves, tries them sooner and looks at them more closely.
- It looks one move deeper when only one move is good.
