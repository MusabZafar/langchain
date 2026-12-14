from langchain_app.router import router_model


def main():
    llm = router_model()
    print("Messages go to AgentRouter. Type exit to quit.")
    while True:
        query = input("Your query: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if query:
            try:
                print(llm.invoke(query).content)
            except Exception:
                print("Request failed. Verify the router configuration.")


if __name__ == "__main__":
    main()
