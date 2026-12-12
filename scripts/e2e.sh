#!/usr/bin/env bash
# End-to-end checks on the emulator: real SMS delivery (adb emu sms send), spam placement, notifications,
# one sender in both tabs, mute, multipart, learning from feedback, the learning entries page, an SMS that starts a killed Sift, a rescan of
# all history, the re-check after a retrain, role loss + reconcile, Doze, search. Emulator only.
#
#   scripts/emulator.sh          # boot the AVD (once)
#   scripts/e2e.sh               # build + install the debug app, run every scenario
#   SKIP_INSTALL=1 scripts/e2e.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

SERIAL=${ANDROID_SERIAL:-emulator-5554}
case "$SERIAL" in
  emulator-*) ;;
  *) echo "refusing to run against $SERIAL: e2e.sh only drives emulators" >&2; exit 2 ;;
esac
A="adb -s $SERIAL"
PKG=dev.ashik.sift
DBG=content://dev.ashik.sift.debug
OUT=scripts/out
mkdir -p "$OUT"
PASSED=0
FAILED=0
RUN=$(printf '%03d' $((RANDOM % 1000)))
num() { echo "650${RUN}$(printf '%04d' "$1")"; }

pass() { echo "  PASS  $*"; PASSED=$((PASSED + 1)); }
fail() { echo "  FAIL  $*"; FAILED=$((FAILED + 1)); }
step() { echo; echo "== $*"; }

send_sms() { $A emu sms send "$1" "$2" >/dev/null; }
idle() { $A shell content call --uri "$DBG" --method awaitIdle >/dev/null 2>&1; }
conversations() { $A shell content query --uri "$DBG/conversations" 2>/dev/null | tr -d '\r'; }
messages() { $A shell content query --uri "$DBG/messages" 2>/dev/null | tr -d '\r'; }
field() { grep -oE "(^|[ ,])$1=[^,]*" | head -1 | sed -E "s/^[ ,]?$1=//"; }
conv_field() { conversations | grep -F "address=$1," | head -1 | field "$2"; }
# conv_in <address> <folder> <field>: the field of the conversation's row in that tab.
conv_in() { conversations | grep -F "address=$1," | grep -F "folder=$2," | head -1 | field "$3"; }
msg_field() { messages | grep -F "address=$1," | head -1 | field "$2"; }
# Capture first, then match: `grep -q` exiting early would SIGPIPE adb and fail the pipeline under pipefail.
notified() { local d; d=$($A shell dumpsys notification --noredact 2>/dev/null | tr -d '\r' | grep -A60 "pkg=$PKG"); [[ "$d" == *"$1"* ]]; }
call() { $A shell content call --uri "$DBG" --method "$1" ${2:+--arg "$2"} 2>/dev/null | tr -d '\r'; }

# wait_until <seconds> <command...>: polls until the command succeeds.
wait_until() {
  local secs=$1; shift
  for _ in $(seq 1 $((secs * 4))); do
    if "$@"; then return 0; fi
    sleep 0.25
  done
  return 1
}
folder_is() { [[ "$(conv_field "$1" folder)" == "$2" ]]; }
has_message() { local m; m=$(messages); [[ "$m" == *"$1"* ]]; }
engine_field() { $A shell content query --uri "$DBG/engine" 2>/dev/null | tr -d '\r' | field "$1"; }

# Screen automation: dump the UI with uiautomator, then find nodes by text or content description.
ui_dump() { $A shell uiautomator dump /sdcard/sift-e2e-ui.xml >/dev/null 2>&1; $A shell cat /sdcard/sift-e2e-ui.xml >"$OUT/ui.xml"; }
# ui_find <label> [<anchor>]: center of the node whose text or content-desc is <label>; with <anchor>, the one
# vertically nearest the node containing <anchor> (e.g. the delete button in that list row).
ui_find() {
  python3 -I - "$OUT/ui.xml" "$1" "${2:-}" <<'PY'
import re, sys, xml.etree.ElementTree as ET
nodes = list(ET.parse(sys.argv[1]).getroot().iter("node"))
label = lambda n: (n.get("text") or "") + "\n" + (n.get("content-desc") or "")
def center(n):
    x1, y1, x2, y2 = map(int, re.findall(r"\d+", n.get("bounds")))
    return (x1 + x2) // 2, (y1 + y2) // 2
targets = [n for n in nodes if sys.argv[2] in (n.get("text"), n.get("content-desc"))]
if sys.argv[3]:
    anchor = next((n for n in nodes if sys.argv[3] in label(n)), None)
    if anchor is None: sys.exit(1)
    targets.sort(key=lambda n: abs(center(n)[1] - center(anchor)[1]))
if not targets: sys.exit(1)
print(*center(targets[0]))
PY
}
ui_tap() { local xy; ui_dump; xy=$(ui_find "$@") || return 1; $A shell input tap $xy; }
ui_has() { ui_dump; python3 -I -c 'import sys, xml.etree.ElementTree as ET; sys.exit(not any(sys.argv[2] in (n.get("text") or "") + (n.get("content-desc") or "") for n in ET.parse(sys.argv[1]).getroot().iter("node")))' "$OUT/ui.xml" "$1"; }

step "Setup ($SERIAL, run $RUN)"
if [[ -z "${SKIP_INSTALL:-}" ]]; then
  ANDROID_SERIAL=$SERIAL ./gradlew --console=plain -q :app:installDebug || { echo "install failed"; exit 1; }
fi
$A shell cmd role add-role-holder android.app.role.SMS "$PKG" >/dev/null
[[ "$($A shell cmd role get-role-holders android.app.role.SMS | tr -d '\r')" == "$PKG" ]] && pass "Sift holds the SMS role" || fail "role not held"
$A logcat -c
$A shell am start -W -n "$PKG/.ui.MainActivity" >/dev/null
sleep 2
$A shell input keyevent KEYCODE_HOME
idle
# Learning persists across runs; forget it so each run starts from the base model and "the model misses it" holds.
call forgetLearning >/dev/null

step "Incoming ham and spam"
HAM="Dinner at 7? I booked the usual place $RUN"
SPAM="WINNER! Claim your 1000 USD gift card now at http://bit.ly/x9z $RUN"
send_sms "$(num 1)" "$HAM"
send_sms "$(num 2)" "$SPAM"
wait_until 15 folder_is "$(num 1)" 0 && pass "ham landed in Inbox" || fail "ham folder=$(conv_field "$(num 1)" folder)"
wait_until 15 folder_is "$(num 2)" 1 && pass "spam landed in Spam" || fail "spam folder=$(conv_field "$(num 2)" folder)"
wait_until 5 notified "$HAM" && pass "ham notified" || fail "no notification for ham"
notified "$SPAM" && fail "spam was notified" || pass "spam not notified"

step "One notification per message"
# A second message from the same sender while the first is unread gets a notification of its own.
HAM2="Running ten minutes late, save me a seat $RUN"
send_sms "$(num 1)" "$HAM2"
both_notified() { notified "$HAM" && notified "$HAM2"; }
wait_until 15 both_notified && pass "each message from one sender has its own notification" \
  || fail "first shown: $(notified "$HAM" && echo yes || echo no), second shown: $(notified "$HAM2" && echo yes || echo no)"
# Swiping one away in the shade marks that message read, in Room and the SMS store; the sender's other one stays.
body_read() { messages | grep -F "body=$1" | head -1 | field read; }
store_read() { $A shell content query --uri content://sms --projection read:body --where "address='$1'" 2>/dev/null | tr -d '\r' | grep -F "body=$2" | head -1 | field read; }
swipe_away() {
  local xy
  $A shell cmd statusbar expand-notifications
  sleep 1
  ui_dump
  xy=$(ui_find "$1") || return 1
  $A shell input swipe 300 "${xy#* }" 1000 "${xy#* }" 200
}
is_read() { [[ "$(body_read "$1")" == "1" ]]; }
swipe_away "$HAM" || fail "the first message's notification isn't in the shade"
wait_until 10 is_read "$HAM" && pass "swiping a notification away marks its message read" || fail "dismissed message read=$(body_read "$HAM")"
[[ "$(store_read "$(num 1)" "$HAM")" == "1" ]] && pass "the SMS store has it read too" || fail "SMS store read=$(store_read "$(num 1)" "$HAM")"
notified "$HAM" && fail "the dismissed notification is still showing" || pass "the dismissed notification is gone"
[[ "$(body_read "$HAM2")" == "0" ]] && notified "$HAM2" && pass "the sender's other message stays unread and notified" \
  || fail "other message read=$(body_read "$HAM2"), shown: $(notified "$HAM2" && echo yes || echo no)"
$A shell cmd statusbar collapse
# The sender's next message doesn't bring the dismissed one back.
HAM3="Found parking, walking over now $RUN"
send_sms "$(num 1)" "$HAM3"
wait_until 15 notified "$HAM3" && pass "the next message is notified" || fail "no notification for the next message"
notified "$HAM" && fail "the dismissed message came back" || pass "the dismissed message stays dismissed"

step "One sender, both tabs"
# One thread with a needed message and a scam: each tab shows only its own message, and opening the thread in one tab
# marks only that tab's message read.
send_sms "$(num 9)" "$HAM"
send_sms "$(num 9)" "$SPAM"
both_tabs() { [[ "$(conv_in "$(num 9)" 0 unreadCount)" == "1" && "$(conv_in "$(num 9)" 1 unreadCount)" == "1" ]]; }
wait_until 15 both_tabs && pass "the thread is in both tabs with one unread message each" \
  || fail "Inbox unread=$(conv_in "$(num 9)" 0 unreadCount) Spam unread=$(conv_in "$(num 9)" 1 unreadCount)"
$A shell am start -W -a android.intent.action.VIEW -d "'sift://thread/$(conv_in "$(num 9)" 1 threadId)?folder=1'" -n "$PKG/.ui.MainActivity" >/dev/null
spam_view_read() { [[ "$(conv_in "$(num 9)" 1 unreadCount)" == "0" ]]; }
wait_until 10 spam_view_read && pass "opening its Spam view marks the scam read" || fail "Spam unread=$(conv_in "$(num 9)" 1 unreadCount)"
[[ "$(conv_in "$(num 9)" 0 unreadCount)" == "1" ]] && pass "its Inbox message stays unread" || fail "Inbox unread=$(conv_in "$(num 9)" 0 unreadCount)"
$A shell input keyevent KEYCODE_HOME

step "Mute"
# Muting a conversation in Inbox stops its notifications there while its messages still arrive unread. Spam offers Mute
# only with spam notifications on (they're off here).
MUTE1="Your table for two is confirmed for 8 pm $RUN"
MUTE2="Reminder: your table is held for 15 minutes $RUN"
MUTE3="Thanks for dining with us, see you soon $RUN"
open_view() { $A shell am start -W -a android.intent.action.VIEW -d "'sift://thread/$(conv_in "$1" "$2" threadId)?folder=$2'" -n "$PKG/.ui.MainActivity" >/dev/null; sleep 1; }
menu_offers() { ui_dump; ui_find "$1" >/dev/null; }
send_sms "$(num 11)" "$MUTE1"
wait_until 15 notified "$MUTE1" || fail "no notification for the first message"
open_view "$(num 11)" 0
ui_tap "More options" && sleep 1 && ui_tap "Mute" && sleep 1
ui_has "Muted" && pass "Mute marks the open conversation muted" || fail "no Muted icon after tapping Mute"
$A shell input keyevent KEYCODE_HOME
send_sms "$(num 11)" "$MUTE2"
mute_unread() { [[ "$(conv_in "$(num 11)" 0 unreadCount)" == "1" ]]; }
wait_until 15 mute_unread && pass "a muted conversation's new message arrives unread" || fail "unread=$(conv_in "$(num 11)" 0 unreadCount)"
idle
sleep 2
notified "$MUTE2" && fail "a muted conversation's message was notified" || pass "a muted conversation's message isn't notified"
$A shell am start -W -f 0x10008000 -n "$PKG/.ui.MainActivity" >/dev/null # new, cleared task: start at the Inbox
sleep 1
ui_has "Muted" && pass "the list marks it muted" || fail "no Muted icon in the list"
open_view "$(num 11)" 0
ui_tap "More options" && sleep 1 && ui_tap "Unmute" && sleep 1
! ui_has "Muted" && pass "Unmute clears it" || fail "still muted after Unmute"
open_view "$(num 9)" 1
ui_tap "More options" && sleep 1
menu_offers "Delete conversation" && ! menu_offers "Mute" && pass "Spam doesn't offer Mute with spam notifications off" \
  || fail "the Spam view's menu: $(menu_offers "Mute" && echo "offers Mute" || echo "isn't open")"
$A shell input keyevent KEYCODE_BACK
$A shell input keyevent KEYCODE_HOME
send_sms "$(num 11)" "$MUTE3"
wait_until 15 notified "$MUTE3" && pass "after Unmute its messages notify again" || fail "no notification after Unmute"

step "Multipart"
LONG=$(printf 'Long message %s part ' "$RUN"; for i in $(seq 1 40); do printf 'word%02d ' "$i"; done)
LONG=${LONG:0:400}
send_sms "$(num 3)" "$LONG"
if wait_until 15 has_message "Long message $RUN"; then
  BODY=$($A shell content query --uri content://sms --projection body --where "address='$(num 3)'" | tr -d '\r')
  COUNT=$(echo "$BODY" | grep -c '^Row:')
  [[ "$COUNT" == "1" && "$BODY" == *"${LONG: -20}"* ]] && pass "400-char message stored as one message" || fail "multipart stored as $COUNT rows"
else
  fail "multipart message never arrived"
fi

step "Learning from feedback"
# A "pig butchering" opener: no link or ask yet, so the base model misses it even from a first-contact number
# (p < 0.02) and it stays in the Inbox. Variants are near-duplicates (n-gram cosine 0.94 / 0.86).
FAM_A="Good morning! It was nice meeting you at the conference in Denver. Are you free for coffee next week? $RUN"
FAM_B="Good morning! It was so nice meeting you at the conference in Denver. Are you free for coffee next week? $RUN"
FAM_C="Good morning, it was nice meeting you at the conference in Denver! Are you free for coffee this week? $RUN"
send_sms "$(num 4)" "$FAM_A"
send_sms "$(num 5)" "$FAM_B"
wait_until 15 folder_is "$(num 5)" 0 && pass "new scam family starts in Inbox (model misses it)" || fail "family B folder=$(conv_field "$(num 5)" folder)"
idle
call markAllRead >/dev/null # a baseline: which messages the model's verdicts make unread
RES=$(call markSpam "$(msg_field "$(num 4)" id)")
[[ "$RES" == *"marked=true"* ]] || fail "markSpam result: $RES"
folder_is "$(num 4)" 1 && pass "the marked message's conversation moved to Spam" || fail "marked folder=$(conv_field "$(num 4)" folder)"
# The near-duplicate moves with the re-check that follows the retrain.
near_dup_moved() { folder_is "$(num 5)" 1 && [[ "$(msg_field "$(num 5)" reason)" == "SIMILAR_TO_SPAM" ]]; }
wait_until 20 near_dup_moved && pass "near-duplicate moved with SIMILAR_TO_SPAM" || fail "family B reason=$(msg_field "$(num 5)" reason)"
is_unread() { [[ "$(msg_field "$1" read)" == "0" ]]; }
wait_until 5 is_unread "$(num 5)" && pass "the message the model moved is unread" || fail "moved near-duplicate read=$(msg_field "$(num 5)" read)"
[[ "$(msg_field "$(num 4)" read)" == "1" ]] && pass "the message you marked stays read" || fail "marked message read=$(msg_field "$(num 4)" read)"
send_sms "$(num 6)" "$FAM_C"
wait_until 15 folder_is "$(num 6)" 1 && pass "new variant from a new sender lands in Spam" || fail "family C folder=$(conv_field "$(num 6)" folder)"
[[ "$(msg_field "$(num 6)" reason)" == "SIMILAR_TO_SPAM" ]] && pass "reason SIMILAR_TO_SPAM" || fail "family C reason=$(msg_field "$(num 6)" reason)"
notified "$FAM_C" && fail "learned spam was notified" || pass "learned spam not notified"
call markNotSpam "$(msg_field "$(num 6)" id)" >/dev/null
folder_is "$(num 6)" 0 && pass "not spam moves it back to Inbox" || fail "after markNotSpam folder=$(conv_field "$(num 6)" folder)"

step "Learning entries"
# Deleting an entry only takes effect, with one retrain, once the page is left: the engine forgets it and the
# message loses its mark.
idle
EX0=$(engine_field examples)
V0=$(engine_field modelVersion)
$A shell am start -W -f 0x10008000 -n "$PKG/.ui.MainActivity" >/dev/null # new, cleared task: start at the Inbox
sleep 1
ui_tap "Settings" && sleep 1 && ui_tap "Learning entries" && sleep 1
ui_has "$FAM_A" && pass "Settings → Learning entries lists the marks ($EX0)" || fail "the marked scam isn't listed"
ui_tap "Delete entry" "$FAM_A" && sleep 1
ui_has "$FAM_A" && fail "deleted entry still listed" || pass "deleted entry leaves the list"
sleep 4 # longer than the retrain debounce
[[ "$(engine_field examples)" == "$EX0" && "$(engine_field modelVersion)" == "$V0" ]] \
  && pass "nothing forgotten or retrained while the page is open" \
  || fail "engine changed while on the page: examples=$(engine_field examples) version=$(engine_field modelVersion)"
$A shell input keyevent KEYCODE_BACK
retrained() { [[ "$(engine_field examples)" == "$((EX0 - 1))" && "$(engine_field modelVersion)" == "$((V0 + 1))" ]]; }
wait_until 20 retrained && pass "leaving the page forgets the entry and retrains once" \
  || fail "after leaving: examples=$(engine_field examples) version=$(engine_field modelVersion) (was $EX0, $V0)"
wait_until 20 folder_is "$(num 5)" 0 && pass "the near-duplicate it had pulled into Spam returns to Inbox" \
  || fail "near-duplicate folder=$(conv_field "$(num 5)" folder) reason=$(msg_field "$(num 5)" reason)"
# The mark goes too: the message is judged again by the retrained model, which misses this opener on its own.
unmarked() { local u; u=$(msg_field "$(num 4)" userLabel); [[ -z "$u" || "$u" == "NULL" ]] && folder_is "$(num 4)" 0; }
wait_until 20 unmarked && pass "the deleted entry's message loses its mark and gets the model's own verdict" \
  || fail "after deleting its entry: userLabel=$(msg_field "$(num 4)" userLabel) folder=$(conv_field "$(num 4)" folder) reason=$(msg_field "$(num 4)" reason)"
wait_until 5 is_unread "$(num 4)" && pass "the message the model judged again is unread" || fail "re-judged message read=$(msg_field "$(num 4)" read)"
$A shell input keyevent KEYCODE_BACK
$A shell input keyevent KEYCODE_HOME

step "Cold start"
# Android kills Sift in the background to free memory, and the next SMS starts it again. That message's verdict must
# already know the marks: a near-duplicate of a marked message that starts the process lands in Spam.
COLD_A="Hello, is this Daniel? We spoke at the wine tasting in Napa last month. I'd love to catch up over lunch soon. $RUN"
COLD_B="Hello, is this Daniel? We spoke at the wine tasting in Napa last month. Would love to catch up over lunch soon. $RUN"
send_sms "$(num 12)" "$COLD_A"
wait_until 15 folder_is "$(num 12)" 0 && pass "a new opener starts in Inbox" || fail "opener folder=$(conv_field "$(num 12)" folder)"
idle
call markSpam "$(msg_field "$(num 12)" id)" >/dev/null
idle
running() { [[ -n "$($A shell pidof "$PKG" | tr -d '\r')" ]]; }
# `am kill` stands in for the low-memory killer. It only kills a background process, so it succeeds once the re-check the
# mark started has finished. Nothing may query the debug provider until the SMS arrives: that would start Sift itself.
killed() { $A shell am kill "$PKG" >/dev/null 2>&1; ! running; }
wait_until 90 killed && pass "Sift's process was killed in the background" || fail "Sift still running"
send_sms "$(num 13)" "$COLD_B"
wait_until 30 running && pass "the SMS started Sift" || fail "the SMS didn't start Sift"
wait_until 30 folder_is "$(num 13)" 1 && pass "its near-duplicate of the marked opener lands in Spam" \
  || fail "near-duplicate at a cold start: folder=$(conv_field "$(num 13)" folder) reason=$(msg_field "$(num 13)" reason)"
[[ "$(msg_field "$(num 13)" reason)" == "SIMILAR_TO_SPAM" ]] && pass "reason SIMILAR_TO_SPAM" || fail "cold start reason=$(msg_field "$(num 13)" reason)"

step "Backfill and rescan of all history"
# Old history is classified like any other: the backfill has no time window.
seed_stat() { call seedStats | grep -oE "$1=[0-9]+" | cut -d= -f2; }
SEEDED=$(call seedHistory 800 | grep -oE 'seeded=[0-9]+' | cut -d= -f2)
[[ "${SEEDED:-0}" -eq 800 ]] && pass "seeded 800 messages from 100-400 days ago" || fail "seedHistory=$SEEDED"
all_seeds_classified() { [[ "$(seed_stat classified)" -eq 800 ]]; }
wait_until 180 all_seeds_classified && pass "the backfill classified all 800 old messages" || fail "backfill classified $(seed_stat classified) of 800"
SCAMS=$(seed_stat scams)
FLAGGED=$(seed_stat scamsFlagged)
WRONG=$(seed_stat ordinaryFlagged)
(( FLAGGED * 10 >= SCAMS * 9 )) && pass "old scams in Spam ($FLAGGED of $SCAMS)" || fail "old scams in Spam: $FLAGGED of $SCAMS"
(( WRONG * 10 <= 800 - SCAMS )) && pass "old ordinary texts mostly stay out of Spam ($WRONG flagged)" || fail "ordinary texts in Spam: $WRONG"
scan_dump() { $A shell dumpsys notification --noredact 2>/dev/null | tr -d '\r' | grep -A40 "pkg=$PKG"; }
scan_progress() { local d; d=$(scan_dump); [[ "$d" == *"Rescanning messages"* && "$d" == *android.progressMax* ]]; }
no_scan_progress() { ! scan_progress; }
scan_foreground() {
  local d; d=$($A shell dumpsys activity services "$PKG" 2>/dev/null | tr -d '\r')
  [[ "$d" == *SystemForegroundService* && "$d" == *"isForeground=true"* ]]
}
scan_done() { notified "Rescan complete"; }
# Started with the UI showing, as from Settings: Android only lets a visible app start a foreground service.
$A shell am start -W -n "$PKG/.ui.MainActivity" >/dev/null
call rescan >/dev/null
wait_until 15 scan_progress && pass "progress notification while rescanning" || fail "no rescan progress notification"
scan_foreground && pass "rescan runs as a foreground service" || fail "rescan isn't running in the foreground"
wait_until 180 scan_done && pass "summary notification when done" || fail "no rescan summary notification"
CHECKED=$(scan_dump | grep -m1 -oE 'Checked [0-9,]+ messages' | grep -oE '[0-9,]+' | tr -d ,)
(( ${CHECKED:-0} >= 800 )) && pass "the rescan checked every message ($CHECKED)" || fail "summary: checked ${CHECKED:-?}"
wait_until 10 no_scan_progress && pass "progress notification removed" || fail "progress notification left behind"
$A shell input keyevent KEYCODE_HOME

step "Re-check after a retrain"
# The re-check that follows every retrain covers all of history, however old. Marking one old seeded parcel scam
# "not spam" makes its copies from other senders near-duplicates of a not-spam message.
rechecks() { local d; d=$($A logcat -d -s WM-WorkerWrapper:I 2>/dev/null); echo "$d" | grep -F RecheckWorker | grep -cF SUCCESS; }
recheck_progress() { local d; d=$(scan_dump); [[ "$d" == *"Re-checking messages"* ]]; }
R0=$(rechecks)
F0=$(seed_stat scamsFlagged)
# (Matched here: the device shell strips quotes inside --where, and a "+" number then compares as a number.)
SEED0=$($A shell content query --uri content://sms --projection _id:address 2>/dev/null | tr -d '\r' | grep -E "address=\+15550190000$" | field _id)
call markAllRead >/dev/null
[[ "$(seed_stat unread)" == "0" ]] || fail "seeds still unread before the mark: $(seed_stat unread)"
call markNotSpam "$SEED0" >/dev/null
wait_until 30 recheck_progress && pass "re-check progress notification" || fail "no re-check progress notification"
recheck_ran() { [[ "$(rechecks)" -gt "$R0" ]]; }
wait_until 120 recheck_ran && pass "a re-check of all history ran after the retrain" || fail "no re-check after the mark"
F1=$(seed_stat scamsFlagged)
(( F1 <= F0 - 100 )) && pass "the re-check moved old copies out of Spam ($F0 -> $F1 flagged)" || fail "old copies still flagged: $F0 -> $F1"
# Every copy the re-check moved is unread, in Sift and in the SMS store; the one you marked moved too but stays read.
U1=$(seed_stat unread)
(( U1 >= F0 - F1 - 1 )) && pass "every message the re-check moved is unread ($U1 unread)" || fail "only $U1 unread after $((F0 - F1 - 1)) moved by the re-check"
SEEDS=$($A shell content query --uri content://sms --projection _id:address:read 2>/dev/null | tr -d '\r' | grep -E "address=\+1555019[0-9]{4}, ")
PU=$(echo "$SEEDS" | grep -c ', read=0$')
[[ "$PU" == "$U1" ]] && pass "the SMS store has the same messages unread" || fail "SMS store unread=$PU, Sift unread=$U1"
[[ "$(echo "$SEEDS" | grep -E "_id=$SEED0, " | field read)" == "1" ]] && pass "the message you marked stays read" || fail "marked seed read=$(echo "$SEEDS" | grep -E "_id=$SEED0, " | field read)"
# Leave no "not spam" mark on a template that release_smoke.sh sends as spam.
call forgetLearning "$SEED0" >/dev/null
$A shell input keyevent KEYCODE_HOME

step "Role loss and reconcile"
GM=com.google.android.apps.messaging
if $A shell pm path "$GM" >/dev/null 2>&1; then
  $A shell cmd role add-role-holder android.app.role.SMS "$GM" >/dev/null
  # Google Messages only stores SMS once it has been launched; bring it up, then deliver.
  $A shell monkey -p "$GM" -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1
  sleep 5
  OUTSIDE="Sent while Google Messages was default $RUN"
  send_sms "$(num 7)" "$OUTSIDE"
  sleep 10
  $A shell input keyevent KEYCODE_HOME
  $A shell cmd role add-role-holder android.app.role.SMS "$PKG" >/dev/null
  sleep 2
  $A shell am start -W -n "$PKG/.ui.MainActivity" >/dev/null
  if wait_until 30 has_message "$OUTSIDE"; then pass "reconcile imported a message received while another app was default"; else
    if [[ "$($A shell content query --uri content://sms --projection body | tr -d '\r')" == *"$OUTSIDE"* ]]; then
      fail "message is in the provider but wasn't reconciled"
    else
      echo "  SKIP  Google Messages didn't store the message (first-run state); reconcile not exercised"
    fi
  fi
  $A shell input keyevent KEYCODE_HOME
else
  echo "  SKIP  Google Messages not installed"
fi
[[ "$($A shell cmd role get-role-holders android.app.role.SMS | tr -d '\r')" == "$PKG" ]] && pass "role restored" || fail "role not restored"

step "Doze"
$A shell dumpsys deviceidle force-idle >/dev/null
DOZE="Doze check from Alex $RUN"
send_sms "$(num 8)" "$DOZE"
wait_until 5 notified "$DOZE" && pass "notification within 5 s while in Doze" || fail "no notification in Doze"
$A shell dumpsys deviceidle unforce >/dev/null

step "Search"
# Spaces and punctuation don't count: "ab1234…" finds "AB-12 34-…", and the number finds its sender however it's spaced.
FIND="My PNR is AB-12 34-$RUN"
send_sms "$(num 10)" "$FIND"
wait_until 15 folder_is "$(num 10)" 0 || fail "the message to find isn't in Inbox (folder=$(conv_field "$(num 10)" folder))"
$A shell am start -W -f 0x10008000 -n "$PKG/.ui.MainActivity" >/dev/null # new, cleared task: start at the Inbox
sleep 1
$A shell input swipe 540 250 540 20 150 # the message's heads-up notification covers the top bar
sleep 1
ui_tap "Search" && sleep 1
ui_has "Close search" || fail "Search didn't open the search bar"
$A shell input text "ab1234$RUN" && sleep 1
ui_has "ab1234$RUN" && ui_has "$FIND" && ! ui_has "$DOZE" && pass "\"ab1234$RUN\" finds \"AB-12 34-$RUN\" and only it" \
  || fail "the search for ab1234$RUN didn't narrow the list to its message"
ui_tap "$FIND" && sleep 1
ui_has "More options" && ui_has "$FIND" && pass "the result opens its conversation" || fail "the result didn't open its conversation"
found_read() { [[ "$(conv_in "$(num 10)" 0 unreadCount)" == "0" ]]; }
wait_until 5 found_read && pass "opening the result marks it read" || fail "unread=$(conv_in "$(num 10)" 0 unreadCount)"
$A shell input keyevent KEYCODE_BACK
sleep 1
ui_tap "Clear search" && sleep 1
$A shell input text "650%s$RUN%s0010" && sleep 1
ui_has "650 $RUN 0010" && ui_has "$FIND" && ! ui_has "$DOZE" && pass "\"650 $RUN 0010\" finds its sender" \
  || fail "the search for the number didn't narrow the list"
[[ "$($A shell dumpsys input_method)" == *"mInputShown=true"* ]] && $A shell input keyevent KEYCODE_BACK # the keyboard
$A shell input keyevent KEYCODE_BACK
sleep 1
! ui_has "Close search" && ui_has "$DOZE" && pass "Back closes the search" || fail "Back didn't close the search"
$A shell input keyevent KEYCODE_HOME

step "Screenshots"
$A shell am start -W -n "$PKG/.ui.MainActivity" >/dev/null
sleep 2
$A exec-out screencap -p >"$OUT/e2e_inbox.png" && echo "  saved $OUT/e2e_inbox.png"
$A shell input keyevent KEYCODE_HOME

step "Crash / ANR scan"
LOG=$($A logcat -d 2>/dev/null)
FATALS=$(echo "$LOG" | grep -A2 "FATAL EXCEPTION")
if [[ "$FATALS" == *"Process: $PKG"* ]]; then
  fail "FATAL EXCEPTION in $PKG"
  echo "$LOG" | grep -A15 "FATAL EXCEPTION" | head -30
else
  pass "no crashes"
fi
[[ "$LOG" == *"ANR in $PKG"* ]] && fail "ANR in $PKG" || pass "no ANRs"

echo
echo "e2e: $PASSED passed, $FAILED failed"
[[ $FAILED -eq 0 ]]
