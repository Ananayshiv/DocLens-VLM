"""Teacher question vectors for the demo questions (saved, so evaluation doesn't need the 500M model again)."""
import sys; sys.argv = sys.argv[:1]
import torch
from demo_questions import Q
from teacher import Teacher
t = Teacher("cpu"); t.model.float(); torch.save([t.queries([q])[0] for q, _ in Q], "data/demo_tq.pt")
