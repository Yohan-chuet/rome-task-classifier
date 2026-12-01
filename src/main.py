# import
import argparse


# step 
from src.step.extract_task import Extract
from src.step.embedding import Embedding
from src.step.format_task import FormatTask
from src.step.triplets import Triplets
from src.step.agent_llm import AgentLLM

# Parameters
parser = argparse.ArgumentParser(
    description="Description de votre script"
)
parser.add_argument("-ex", "--extract_task", action="store_true", help="use extract task step")
parser.add_argument("-ft", "--format_task", action="store_true", help="use format task step")
parser.add_argument("-em", "--embedding", action="store_true", help="use embedding step")
parser.add_argument("-qw", "--qwen", action="store_true", help="use Qwen step")
parser.add_argument("-tr", "--triplets", action="store_true", help="use triplets step (training data for the embedding)")


def run_steps(steps):
    for step in steps:
        step.run()

if __name__ == "__main__":
    args = parser.parse_args()
    steps = []  # always in pipeline order: format_task -> embedding -> qwen
    if args.extract_task:
        steps.append(Extract())
    if args.format_task:
        steps.append(FormatTask())
    if args.embedding:
        steps.append(Embedding())
    if args.qwen:
        steps.append(AgentLLM())
    if args.triplets:
        steps.append(Triplets())
    run_steps(steps)

    