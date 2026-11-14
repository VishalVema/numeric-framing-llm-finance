"""
test_classify_v2.py -- checks classify_v2.py on MADE-UP examples of the two dataset formats (not the 200 run
questions), so the rules are tested without being fitted to the data.   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\equivalence_v2\\test_classify_v2.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classify_v2 as c

CASES = [
    # dataset, calculation, question, expected label, expected rule
    ("finqa", "subtract(120, 100), divide(#0, 100)", "what was the percent change in sales from 2018 to 2019?", "EQUIVALENT", "E2"),
    ("finqa", "subtract(120, 100), divide(#0, 100), multiply(#1, const_100)", "what is the growth in revenue between 2017 and 2018?", "EQUIVALENT", "E2"),
    ("finqa", "subtract(120, 100)", "what was the change in cash from 2010 to 2011?", "EQUIVALENT", "E1"),
    ("finqa", "divide(120, 100)", "what is the ratio of 2019 sales to 2018 sales?", "EQUIVALENT", "E3"),
    ("finqa", "divide(120, 100), subtract(#0, const_1)", "what was the growth rate of debt from 2008 to 2009?", "EQUIVALENT", "E4"),
    ("finqa", "subtract(100, 120), divide(#0, 100)", "what percentage decrease occurred in 2011-2012 for payables?", "EQUIVALENT", "E2"),
    ("finqa", "add(10, 20)", "what is the total of the two segments in 2019?", "NON_EQUIVALENT", "N2"),
    ("finqa", "table_average(revenue, none)", "what is the average revenue?", "NON_EQUIVALENT", "N2"),
    ("finqa", "add(10, 20), divide(#0, const_2)", "what is the average of 2018 and 2019?", "NON_EQUIVALENT", "N2"),
    ("finqa", "divide(30, 120)", "what percentage of total revenue came from europe in 2019?", "FLAG", "F2"),
    ("finqa", "divide(30, 120), multiply(#0, const_100)", "what portion of the 2019 total is europe?", "FLAG", "F2"),
    ("finqa", "multiply(30, 120)", "what portion of the plan is vested?", "NON_EQUIVALENT", "N4"),
    ("finqa", "subtract(120, 100), divide(#0, 80)", "what percent of the change from 2018 to 2019 was due to fx?", "NON_EQUIVALENT", "N4"),
    ("finqa", "subtract(120, 100), divide(#0, 80)", "what was the change from 2018 to 2019 relative to the 2017 level?", "NON_EQUIVALENT", "N3"),
    ("finqa", "subtract(108.59, 100), divide(#0, 100)", "what was the percent change in price from 2011 to 2012?", "EQUIVALENT", "E2"),
    ("finqa", "subtract(5, 3)", "what is the difference between segment a and segment b ebitda?", "FLAG", "F3"),
    ("finqa", "subtract(120, 100), divide(#0, 100)", "what is the growth rate in net revenue in 2008?", "FLAG", "F4"),
    ("finqa", "multiply(1327657, 42.61), divide(#0, const_1000000)", "how much was spent on buybacks in 2018 (in millions)?", "FLAG", "F1"),
    ("finqa", "exp(1.05, 3)", "what is the compounded value?", "FLAG", "F1"),
    ("finqa", "garbage", "anything", "FLAG", "F0"),
    ("tatqa", "(711.7-476.2)/476.2", "What was the percentage change in total inventories between 2018 and 2019?", "EQUIVALENT", "E2"),
    ("tatqa", "$1,503-$1,848", "What was the change in consolidated net income between 2018 and 2019?", "EQUIVALENT", "E1"),
    ("tatqa", "172.5 / 194.3 - 1", "What was the percentage increase / (decrease) in net revenue from 2018 to 2019?", "EQUIVALENT", "E4"),
    ("tatqa", "(-30-(-28))/-28", "What was the percentage change in unfunded obligations between 2018 and 2019?", "EQUIVALENT", "E2"),
    ("tatqa", "(462-480)", "What is the change in revenues from other segments between 2018 and 2019?", "EQUIVALENT", "E1"),
    ("tatqa", "(31+25)/2", "What is the average fair value of plan assets in 2018 and 2019?", "NON_EQUIVALENT", "N2"),
    ("tatqa", "567.2-39.5", "What was the difference in the EBITDA between Software Solutions and Data and Analytics?", "FLAG", "F3"),
    ("tatqa", "3.2% - 2.5%", "What is the change in the discount rate from 2018 to 2019?", "EQUIVALENT", "E1"),
    ("tatqa", "24-15", "What is the 2018 deferred tax on overseas earnings, excluding the 15m charge?", "FLAG", "F4"),
    ("tatqa", "", "What is the revenue in 2019?", "FLAG", "F0"),
    ("tatqa", "12/48 * 100", "What is the percentage of Asia revenue in total revenue in 2019?", "FLAG", "F2"),
    ("tatqa", "(5-3)-(4-1)", "What is the change in the difference between 2018 and 2019?", "NON_EQUIVALENT", "N3"),
]


def main():
    bad = []
    for ds, calc, q, lab, rule in CASES:
        got = c.classify(calc, ds, q)
        if (got[0], got[1]) != (lab, rule):
            bad.append(f"{ds} {calc!r} | {q} -> {got[0]} {got[1]} (want {lab} {rule}) {got[3]}")
    print(f"{len(CASES)} made-up cases")
    print("ALL PASS" if not bad else "FAILURES:\n  " + "\n  ".join(bad))
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
