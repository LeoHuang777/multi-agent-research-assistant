from agents.orchestrator import Orchestrator


def main():
    print("=" * 60)
    print("   🎓 Multi-Agent 学术研究助手")
    print("=" * 60)

    question = input("\n请输入你的研究问题（中英文均可）：\n> ")

    orchestrator = Orchestrator()
    report = orchestrator.run(question, max_papers=3)

    print("\n--- 报告预览（前1000字）---")
    print(report[:1000])
    print("\n（完整报告已保存到 reports/ 文件夹）")


if __name__ == "__main__":
    main()