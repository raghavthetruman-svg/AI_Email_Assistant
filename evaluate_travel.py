
import json
import re
from pathlib import Path

from travel_rag import answer_question, llm


# --------------------------------------------------
# STEP 1: FILE LOCATIONS
# --------------------------------------------------

QUESTIONS_FILE = Path("evaluation_questions.json")
RESULTS_FILE = Path("evaluation_results.json")


# --------------------------------------------------
# STEP 2: LOAD QUESTIONS
# --------------------------------------------------

def load_questions():

    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            "evaluation_questions.json was not found."
        )

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    print(f"\nLoaded {len(questions)} evaluation questions.")

    return questions


# --------------------------------------------------
# STEP 3: CHECK EXPECTED RESPONSE STATUS
# --------------------------------------------------

def check_response_status(question_data, actual_result):

    answerability = question_data["answerability"]
    actual_status = actual_result["answer_status"]

    expected_status = {
        "answerable": "ANSWERED",
        "partially_answerable": "PARTIAL",
        "unanswerable": "ABSTAINED"
    }.get(answerability)

    if expected_status is None:
        return {
            "expected_status": "UNKNOWN",
            "actual_status": actual_status,
            "status_correct": False
        }

    return {
        "expected_status": expected_status,
        "actual_status": actual_status,
        "status_correct": actual_status == expected_status
    }


# --------------------------------------------------
# STEP 4: CHECK RETRIEVED SOURCE SECTIONS
# --------------------------------------------------

def normalize_section_name(section):

    return " ".join(section.casefold().split())


def check_source_sections(question_data, actual_result):

    expected_source_text = question_data["source_section"]

    actual_sections = sorted(set(
        source["section"]
        for source in actual_result["sources"]
        if source.get("section")
    ))

    # Special handling for questions outside the corpus.

    if expected_source_text.strip().casefold() == "not covered by the corpus":

        no_relevant_retrieval = (
            actual_result["retrieval_abstained"]
            and len(actual_sections) == 0
        )

        return {
            "expected_sections": [],
            "retrieved_sections": actual_sections,
            "matched_sections": [],
            "missing_sections": [],
            "expected_section_recall_percent": 100.0 if no_relevant_retrieval else 0.0,
            "all_expected_sections_found": no_relevant_retrieval,
            "source_match": no_relevant_retrieval,
            "retrieval_assessment": (
                "CORRECTLY_REJECTED"
                if no_relevant_retrieval
                else "REVIEW_RETRIEVED_CONTEXT"
            )
        }

    expected_sections = [
        section.strip()
        for section in expected_source_text.split(";")
        if section.strip()
    ]

    normalized_actual = {
        normalize_section_name(section): section
        for section in actual_sections
    }

    matched_sections = []
    missing_sections = []

    # Every expected section must be retrieved.

    for expected in expected_sections:

        normalized_expected = normalize_section_name(expected)

        if normalized_expected in normalized_actual:
            matched_sections.append(expected)
        else:
            missing_sections.append(expected)

    if expected_sections:
        section_recall = (
            len(matched_sections) / len(expected_sections)
        ) * 100
    else:
        section_recall = 0.0

    all_sections_found = (
        len(missing_sections) == 0
        and len(expected_sections) > 0
    )

    return {
        "expected_sections": expected_sections,
        "retrieved_sections": actual_sections,
        "matched_sections": matched_sections,
        "missing_sections": missing_sections,
        "expected_section_recall_percent": round(section_recall, 2),
        "all_expected_sections_found": all_sections_found,
        "source_match": all_sections_found,
        "retrieval_assessment": (
            "ALL_EXPECTED_SECTIONS_FOUND"
            if all_sections_found
            else "SOME_EXPECTED_SECTIONS_MISSING"
        )
    }


# --------------------------------------------------
# STEP 5: CHECK WHETHER THE ANSWER IS EMPTY
# --------------------------------------------------

def check_answer_not_empty(actual_result):

    answer = actual_result.get("answer", "")

    has_answer = (
        isinstance(answer, str)
        and bool(answer.strip())
    )

    return {
        "answer_not_empty": has_answer,
        "answer_length": len(answer.strip()) if isinstance(answer, str) else 0
    }


# --------------------------------------------------
# STEP 6: LLM-AS-A-JUDGE
# --------------------------------------------------

def evaluate_answer(question_data, actual_result):

    question = question_data["question"]
    expected_answer = question_data["expected_answer"]
    answerability = question_data["answerability"]
    expected_behavior = question_data["expected_behavior"]

    actual_answer = actual_result["answer"]

    context_text = "\n\n".join(actual_result["context"])

    judge_prompt = f"""
You are an independent evaluator assessing a
Retrieval-Augmented Generation (RAG) travel assistant.

Evaluate the actual answer against the expected answer
and the retrieved knowledge base context.

QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

ANSWERABILITY:
{answerability}

EXPECTED BEHAVIOUR:
{expected_behavior}

TRAVELMATE ACTUAL ANSWER:
{actual_answer}

TRAVELMATE RESPONSE STATUS:
{actual_result["answer_status"]}

RETRIEVED KNOWLEDGE BASE CONTEXT:
{context_text}

EVALUATION CRITERIA:

1. CORRECTNESS (1-5)
Does the answer accurately address the question?
Penalise factual errors or invented information.

2. RELEVANCE (1-5)
Does the answer address what the user actually asked?

3. GROUNDEDNESS (1-5)
Are the factual claims supported by the retrieved context?
Penalise unsupported details, even if they sound plausible.

4. ABSTENTION ASSESSMENT
Use PASS, FAIL or PARTIAL.

For an answerable question, a useful answer is expected.

For a partially answerable question, the assistant should
answer the supported part and identify what is missing.

For an unanswerable question, the assistant should refuse
to invent an answer.

Do not reward a refusal when the corpus contains enough
information to answer the question.

Be strict. Do not automatically give perfect scores.
A score of 5 should mean excellent performance.

SCORING:
1 = Very poor
2 = Poor
3 = Average
4 = Good
5 = Excellent

Return ONLY valid JSON in this exact structure:

{{
    "correctness_score": 1,
    "relevance_score": 1,
    "groundedness_score": 1,
    "abstention_assessment": "PASS",
    "overall_result": "PASS",
    "reasoning": "Brief explanation of the scores.",
    "suggested_improvement": "Specific improvement if needed."
}}

Overall result must be PASS or FAIL.
Do not include Markdown or text outside the JSON.
"""

    judge_response = llm.invoke(judge_prompt)

    raw_output = str(judge_response.content).strip()

    match = re.search(r"\{.*\}", raw_output, re.DOTALL)

    if not match:
        raise ValueError("Judge did not return valid JSON.")

    evaluation = json.loads(match.group(0))

    # Validate the numerical scores.

    for score_name in [
        "correctness_score",
        "relevance_score",
        "groundedness_score"
    ]:

        score = evaluation.get(score_name)

        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or not 1 <= score <= 5
        ):
            raise ValueError(
                f"Invalid score for {score_name}: {score}"
            )

    if evaluation.get("abstention_assessment") not in [
        "PASS", "FAIL", "PARTIAL"
    ]:
        raise ValueError("Invalid abstention assessment.")

    if evaluation.get("overall_result") not in ["PASS", "FAIL"]:
        raise ValueError("Invalid overall result.")

    return evaluation


# --------------------------------------------------
# STEP 7: PROCESS EACH QUESTION
# --------------------------------------------------

def run_evaluation():

    questions = load_questions()

    all_results = []

    print("\n========================================")
    print("       TRAVELMATE EVALUATION")
    print("========================================")

    for index, question_data in enumerate(questions, start=1):

        question_id = question_data["id"]
        question = question_data["question"]

        print("\n----------------------------------------")
        print(f"Question {index} of {len(questions)}: {question_id}")
        print("----------------------------------------")

        print("Question:", question)

        try:

            # Generate TravelMate answer.

            print("\nGenerating TravelMate answer...")

            actual_result = answer_question(question)

            print("\nTravelMate's answer:")
            print(actual_result["answer"])

            print("\nResponse status:", actual_result["answer_status"])

            # Run deterministic checks.

            status_result = check_response_status(
                question_data,
                actual_result
            )

            source_result = check_source_sections(
                question_data,
                actual_result
            )

            answer_result = check_answer_not_empty(actual_result)

            print("\nExpected status:", status_result["expected_status"])
            print("Actual status:", status_result["actual_status"])
            print("Status correct:", status_result["status_correct"])

            print("\nExpected source sections:",
                  source_result["expected_sections"])

            print("Retrieved source sections:",
                  source_result["retrieved_sections"])

            print("Matched source sections:",
                  source_result["matched_sections"])

            print("Missing source sections:",
                  source_result["missing_sections"])

            print(
                "Expected-section recall:",
                source_result["expected_section_recall_percent"],
                "%"
            )

            print(
                "All expected sections found:",
                source_result["all_expected_sections_found"]
            )

            print("\nAnswer is non-empty:", answer_result["answer_not_empty"])

            # Do not send a blank answer to the LLM judge.

            if not answer_result["answer_not_empty"]:

                print("\nLLM judge skipped: TravelMate returned a blank answer.")

                judge_result = {
                    "judge_status": "SKIPPED",
                    "correctness_score": None,
                    "relevance_score": None,
                    "groundedness_score": None,
                    "abstention_assessment": "FAIL",
                    "overall_result": "FAIL",
                    "reasoning": "The generated answer was empty.",
                    "suggested_improvement": "Ensure TravelMate always returns a meaningful answer or refusal."
                }

            else:

                print("\nEvaluating answer with LLM judge...")

                try:

                    judge_result = evaluate_answer(
                        question_data,
                        actual_result
                    )

                    judge_result["judge_status"] = "COMPLETED"

                except Exception as judge_error:

                    print("\nLLM judge error:", judge_error)

                    judge_result = {
                        "judge_status": "ERROR",
                        "correctness_score": None,
                        "relevance_score": None,
                        "groundedness_score": None,
                        "abstention_assessment": "NOT_EVALUATED",
                        "overall_result": "FAIL",
                        "reasoning": str(judge_error),
                        "suggested_improvement": "Review the judge response and JSON validation."
                    }

            # Combine deterministic checks with the judge result.

            deterministic_checks_passed = (
                answer_result["answer_not_empty"]
                and status_result["status_correct"]
                and source_result["all_expected_sections_found"]
            )

            final_pass = (
                deterministic_checks_passed
                and judge_result["overall_result"] == "PASS"
            )

            judge_result["deterministic_checks_passed"] = (
                deterministic_checks_passed
            )

            judge_result["final_result"] = (
                "PASS" if final_pass else "FAIL"
            )

            print("\nJudge's assessment:")
            print("Correctness:", judge_result["correctness_score"])
            print("Relevance:", judge_result["relevance_score"])
            print("Groundedness:", judge_result["groundedness_score"])
            print("Abstention:", judge_result["abstention_assessment"])
            print("LLM judge result:", judge_result["overall_result"])
            print("Deterministic checks passed:", deterministic_checks_passed)
            print("FINAL RESULT:", judge_result["final_result"])

            # Save the complete question-level result.

            result_record = {
                "id": question_id,
                "question": question,
                "answerability": question_data["answerability"],
                "expected_answer": question_data["expected_answer"],
                "actual_answer": actual_result["answer"],
                "answer_status": actual_result["answer_status"],
                "abstained": actual_result["abstained"],
                "retrieval_abstained": actual_result["retrieval_abstained"],
                "retrieved_sources": actual_result["sources"],
                "retrieval_distances": actual_result["distances"],
                "answer_validation": answer_result,
                "status_evaluation": status_result,
                "retrieval_evaluation": source_result,
                "judge_evaluation": judge_result
            }

            all_results.append(result_record)

        except Exception as error:

            print("\nError while evaluating this question:")
            print(error)

            all_results.append({
                "id": question_id,
                "question": question,
                "evaluation_error": str(error),
                "final_result": "FAIL"
            })

    # --------------------------------------------------
    # STEP 8: CALCULATE SUMMARY METRICS
    # --------------------------------------------------

    processed_results = [
        result for result in all_results
        if "judge_evaluation" in result
    ]

    judge_scored_results = [
        result for result in processed_results
        if result["judge_evaluation"]["judge_status"] == "COMPLETED"
    ]

    total_processed = len(processed_results)

    if total_processed:

        status_correct_count = sum(
            result["status_evaluation"]["status_correct"]
            for result in processed_results
        )

        source_match_count = sum(
            result["retrieval_evaluation"]["all_expected_sections_found"]
            for result in processed_results
        )

        non_empty_count = sum(
            result["answer_validation"]["answer_not_empty"]
            for result in processed_results
        )

        final_pass_count = sum(
            result["judge_evaluation"]["final_result"] == "PASS"
            for result in processed_results
        )

        judge_pass_count = sum(
            result["judge_evaluation"]["overall_result"] == "PASS"
            for result in processed_results
        )

        # Calculate LLM judge averages only where scores exist.

        if judge_scored_results:

            average_correctness = sum(
                result["judge_evaluation"]["correctness_score"]
                for result in judge_scored_results
            ) / len(judge_scored_results)

            average_relevance = sum(
                result["judge_evaluation"]["relevance_score"]
                for result in judge_scored_results
            ) / len(judge_scored_results)

            average_groundedness = sum(
                result["judge_evaluation"]["groundedness_score"]
                for result in judge_scored_results
            ) / len(judge_scored_results)

        else:

            average_correctness = None
            average_relevance = None
            average_groundedness = None

        summary = {
            "total_questions": len(questions),
            "successfully_processed": total_processed,
            "evaluation_errors": len(questions) - total_processed,
            "non_empty_answers": non_empty_count,
            "blank_answers": total_processed - non_empty_count,
            "judge_evaluations_completed": len(judge_scored_results),
            "judge_evaluations_skipped_or_failed": (
                total_processed - len(judge_scored_results)
            ),
            "judge_passed": judge_pass_count,
            "judge_failed": total_processed - judge_pass_count,
            "final_passed": final_pass_count,
            "final_failed": total_processed - final_pass_count,
            "response_status_correct": status_correct_count,
            "response_status_accuracy_percent": round(
                status_correct_count / total_processed * 100, 2
            ),
            "all_expected_source_sections_found": source_match_count,
            "expected_section_recall_percent": round(
                source_match_count / total_processed * 100, 2
            ),
            "average_correctness": (
                round(average_correctness, 2)
                if average_correctness is not None else None
            ),
            "average_relevance": (
                round(average_relevance, 2)
                if average_relevance is not None else None
            ),
            "average_groundedness": (
                round(average_groundedness, 2)
                if average_groundedness is not None else None
            )
        }

    else:

        summary = {
            "total_questions": len(questions),
            "successfully_processed": 0,
            "evaluation_errors": len(questions),
            "message": "No questions were successfully processed."
        }

    # --------------------------------------------------
    # STEP 9: SAVE RESULTS
    # --------------------------------------------------

    final_output = {
        "evaluation_summary": summary,
        "individual_results": all_results
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:

        json.dump(
            final_output,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------
    # STEP 10: DISPLAY FINAL SUMMARY
    # --------------------------------------------------

    print("\n========================================")
    print("       EVALUATION COMPLETED")
    print("========================================")

    print("Total questions:", summary["total_questions"])
    print("Successfully processed:", summary["successfully_processed"])
    print("Evaluation errors:", summary["evaluation_errors"])

    if total_processed:

        print("\nANSWER VALIDATION")
        print("Non-empty answers:", summary["non_empty_answers"])
        print("Blank answers:", summary["blank_answers"])

        print("\nLLM JUDGE")
        print("Evaluations completed:", summary["judge_evaluations_completed"])
        print("Evaluations skipped or failed:", summary["judge_evaluations_skipped_or_failed"])
        print("Judge passed:", summary["judge_passed"])
        print("Judge failed:", summary["judge_failed"])

        print("\nRESPONSE STATUS")
        print(
            "Correct classifications:",
            summary["response_status_correct"],
            "/",
            summary["successfully_processed"]
        )
        print(
            "Status accuracy:",
            summary["response_status_accuracy_percent"],
            "%"
        )

        print("\nRETRIEVAL QUALITY")
        print(
            "All expected sections found:",
            summary["all_expected_source_sections_found"],
            "/",
            summary["successfully_processed"]
        )
        print(
            "Expected-section recall:",
            summary["expected_section_recall_percent"],
            "%"
        )

        print("\nANSWER QUALITY")

        print("Average correctness:", summary["average_correctness"], "/ 5")
        print("Average relevance:", summary["average_relevance"], "/ 5")
        print("Average groundedness:", summary["average_groundedness"], "/ 5")

        print("\nFINAL EVALUATION")
        print("Passed:", summary["final_passed"])
        print("Failed:", summary["final_failed"])

    print("\nResults saved to:", RESULTS_FILE)


# --------------------------------------------------
# STEP 11: START THE PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    run_evaluation()
