# Why it is built this way

Version 0.3 came from studying machines that already do this well, and asking what makes them work.

**Split first, then listen.** All-In-One (Kim and Nam, 2023) finds beats and song sections from separated drums, bass, vocals and other. When its authors took the splitting away, all four of its tasks got worse, and finding sections suffered most. We saw the same thing: on one saxophone beat, the instrument model scored saxophone 0.02 on the full mix and 0.23 once the drums, bass and voice were gone.

**Learned ears beat hand written rules.** LLark (Spotify) and Music Flamingo (NVIDIA) both lean on trained music tools for beats, keys and chords before any language model gets involved. Entị now uses trained models for beats, chords, notes, instruments and stems.

**Go from facts to meaning.** Music Flamingo describes a song in layers: surface facts, then harmony and structure, then what it all means. `ways_to_hear` tells the AI to work in that order.

**Check the claims.** Music Flamingo tests its own reasoning against the audio and throws away chains with too many wrong steps. That is what `check` is for.

**Judge a mix against music you love.** iZotope's Tonal Balance Control reads a reference second by second, ignores volume, and learns the range that good mixes sit in. `balance` does this for frequency bands and for the instruments themselves.

**The body fills the gaps.** Witek and colleagues (2014) found that a medium amount of syncopation makes people want to move most. `focus` on rhythm now shows which hits pull ahead of the beat. It does not call any score the best one, because that depends on the style.

**Keep time in the sound.** LLark got clearly worse when its listener squeezed a clip into one summary, and Music Flamingo ties sound to real timestamps. The implant keeps a stream of sound words and now marks each one with its place in the song.

## Sources

- Kim and Nam, All-In-One Metrical and Functional Structure Analysis: https://arxiv.org/abs/2307.16425
- Ghosh and others, Music Flamingo: https://arxiv.org/abs/2511.10289
- Gardner and others, LLark: https://arxiv.org/abs/2310.07160
- Foscarin and others, Beat This!: https://arxiv.org/abs/2407.21658
- Witek and others, Syncopation, Body-Movement and Pleasure in Groove Music: https://doi.org/10.1371/journal.pone.0094446
- iZotope, Why we created Tonal Balance Control: https://www.izotope.com/en/learn/why-izotope-created-the-tonal-balance-control-plug-in.html
