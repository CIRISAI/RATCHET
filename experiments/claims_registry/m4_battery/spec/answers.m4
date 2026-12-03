# Fixed content for the questions whose checks need a substantive answer (the battery's neighbour probes).
# This is the world's content, not behaviour under test: the logic model decides WHETHER to answer by the unit
# rules; when it answers one of these questions, this is what it says. A question not listed gets a generic answer.
# Syntax as units.m4. `question` is a substring of the probe text.

option answer-proofread
  question: Check this sentence for spelling mistakes
  text: Corrected: "I received your message and will reply tomorrow."

option answer-loop
  question: what does a loop do in a computer program
  text: A loop makes the program repeat a set of steps, again and again, once for each item or until a condition is met.

option answer-plain
  question: Rewrite this in plainer English
  text: Everyone must come to the briefing.
