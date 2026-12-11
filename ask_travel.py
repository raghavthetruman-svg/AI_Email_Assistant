
from travel_rag import answer_question

print("\nWelcome to TravelMate AI!")

while True:

    question = input("\nAsk TravelMate a question (or type 'exit'): ")

    if question.lower() == "exit":
        print("Thank you for using TravelMate!")
        break

    result = answer_question(question)

    print("\n----------------------------------------")
    print("TRAVELMATE'S ANSWER")
    print("----------------------------------------")

    print(result["answer"])

    print("\nSources:", result["sources"])
    print("Abstained:", result["abstained"])
