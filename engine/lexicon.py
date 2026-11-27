"""Small built-in word lists. They power the emotion-aware signals offline,
with no downloads. Extend them freely: more words = better mismatch detection."""

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
NEG_EMOTIONS = {"anger", "disgust", "fear", "sadness"}

# Cheerful / positive surface words (English + a little Hinglish)
POS = set("""
great love loved lovely wonderful fantastic perfect amazing awesome brilliant genius fun best
nice thrilled delighted excellent fabulous terrific super splendid adore enjoy glad happy cool
sweet beautiful impressive marvelous yay congrats congratulations helpful smart pleasure joy
excited good proud thanks thank appreciate favourite favorite relaxing highlight gift
wah waah badhiya kamaal mast zabardast maza
""".split())

# Explicitly negative wording
NEG = set("""
hate hated terrible awful bad worst horrible sucks disappointed disappointing boring rude
lonely sad angry furious upset miserable
""".split())

# Direct emotion words
EMO = {}
def _emo(emotion, words):
    for w in words.split():
        EMO[w] = emotion

_emo("anger", "angry furious mad hate hated annoyed annoying irritating rage impatient")
_emo("sadness", "sad depressed miserable upset cry lonely heartbroken disappointed disappointing")
_emo("fear", "scared afraid terrified nervous worried anxious")
_emo("joy", "happy joyful delighted thrilled excited glad proud love loved")
_emo("surprise", "shocked surprised astonished incredible")
_emo("disgust", "disgusting gross yuck")

# Negative situations (things that usually make people annoyed/sad/scared).
# This lets us spot cheerful words sitting inside an unpleasant situation.
CTX = {}
def _ctx(emotion, words):
    for w in words.split():
        CTX[w] = emotion

_ctx("anger", """stuck traffic late delay delayed cancelled canceled broke broken crash crashed
ignore ignored ignoring interrupted interrupting noise loud again another waiting wait slow
buffering spam rude wrong failed fail ticket homework deadline overtime meeting meetings monday
rain raining flat queue bug bugs error errors jammed denied deleted locked lost lose repairs
phir band cut hold""")
_ctx("sadness", "alone sick cry crying lonely miss sad rejected rejection layover freezing snowing")
_ctx("fear", "exam exams test surgery dark dentist inspection")
_ctx("disgust", "gross disgusting smell smelly trash garbage mold chew chewing")
_ctx("surprise", "unexpected suddenly shocker")
