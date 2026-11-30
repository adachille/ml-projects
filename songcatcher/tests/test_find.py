from songcatcher.find import shortlist


def seg(start: float, speech: float, **kw) -> dict:
    return {"start": start, "end": start + 20, "speech_mean": speech, **kw}


def test_shortlist_drops_talky_segments_and_intros():
    asked = []

    def transcribe(start: float, end: float) -> str:
        asked.append(start)
        return "This is a head gun podcast. Hello and welcome to the show"

    segments = [
        seg(2, 0.05),  # intro theme: dropped by position
        seg(40, 0.05),  # intro after a pre-roll ad: transcribed and dropped
        seg(120, 0.06, text="Hello and welcome to Perfect Person"),  # cached text
        seg(150, 0.3),  # talky: dropped without transcribing
        seg(2900, 0.33),  # talking over the Get Real music bed
        seg(4769, 0.05),  # a song
    ]
    assert shortlist(segments, transcribe) == [segments[-1]]
    assert asked == [40]
