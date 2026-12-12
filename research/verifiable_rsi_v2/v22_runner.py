"""Persist actual GPU work on cache misses; replayed records are not charged twice."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time

from .followup_study import CachedRunner
from .meta_agent import write_json


class TimedCachedRunner(CachedRunner):
    def __init__(self,model,cache,batch_size,event_file):
        super().__init__(model,cache,batch_size)
        event_file=Path(event_file);event_file.parent.mkdir(parents=True,exist_ok=True)
        write_json(event_file.with_suffix('.load.json'),{'load_seconds':self.raw_runner.load_seconds,
                   'model_config_hash':self.model_hash,'batch_size':batch_size})
        actual=self.raw_runner.run_batch
        def measured(*args,**kwargs):
            start=time.perf_counter();records=None
            event={'time':time.time(),'policy':args[2] if len(args)>2 else kwargs.get('policy_id'),
                   'prompt_sha256':hashlib.sha256((args[1] if len(args)>1 else kwargs['system_prompt']).encode()).hexdigest()}
            try:
                records=actual(*args,**kwargs)
                event.update(status='completed',task_generations=len(records),generated_tokens=sum(r.num_tokens for r in records))
                return records
            except Exception as exc:
                event.update(status='failed',error_type=type(exc).__name__)
                raise
            finally:
                event['wall_seconds']=time.perf_counter()-start
                with event_file.open('a') as stream:stream.write(json.dumps(event)+'\n')
        self.raw_runner.run_batch=measured
