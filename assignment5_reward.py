def format_reward(answer: str) -> float:
    return float(answer.strip().startswith("- "))


if __name__ == "__main__":
    print(format_reward("- A thermometer measures temperature."))
    print(format_reward("A thermometer measures temperature."))
    print(format_reward("-A thermometer measures temperature."))