import argparse
from transprobe.training.replay_train import load_frozen,main as replay

def main(stage,max_steps=None):
    if stage=='controls':
        from transprobe.training.train_windows import main as windows
        return windows(max_steps=max_steps)
    assert stage in ['base','static','detection']
    return replay(stage,max_steps)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['base','static','detection','controls']);p.add_argument('--max-steps',type=int);a=p.parse_args();main(a.stage,a.max_steps)
