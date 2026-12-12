"""V2.2 phase budgets and immutable response replay, with zero automatic retries."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from .meta_agent import MatpoolMetaClient, MetaResponseError, BudgetExceededError, strict_object, write_json

CAPS={'connectivity':1,'hard_dev':96,'hard_test':432,'natural':36,'long':111}


class RemoteServiceError(RuntimeError):
    pass


class V22Client(MatpoolMetaClient):
    def __init__(self,out,ledger,phase,local_cap,*,temperature=0.,max_tokens=6000,transport=None):
        if phase not in CAPS or not 0<local_cap<=45:
            raise ValueError('Unknown phase or invalid per-stream cap')
        self.model=os.environ.get('WORKER_MODEL','DeepSeek-V4-Flash')
        self.base_url=os.environ.get('MATPOOL_BASE_URL','https://token.matpool.com/v1')
        super().__init__(out,max_api_calls=local_cap,main_study=True,transport=transport,max_tokens=max_tokens)
        self.ledger=Path(ledger)
        self.phase=phase
        self.temperature=temperature
        self.input_char_limit=200000

    def reserve(self,purpose):
        self.ledger.parent.mkdir(parents=True,exist_ok=True)
        with self.ledger.with_suffix('.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state=json.loads(self.ledger.read_text()) if self.ledger.exists() else {'caps':CAPS,'attempts':[]}
            if state['caps']!=CAPS:raise ValueError('Frozen phase budget changed')
            if len(state['attempts'])>=sum(CAPS.values()) or sum(r['phase']==self.phase for r in state['attempts'])>=CAPS[self.phase]:
                raise BudgetExceededError('V2.2 phase/global attempt cap reached')
            identity=str(self.output_dir.resolve())+':'+purpose
            if any(r['identity']==identity for r in state['attempts']):
                raise MetaResponseError('Reserved request cannot be dispatched twice')
            idx=super().reserve(purpose)
            state['attempts'].append({'identity':identity,'phase':self.phase,'purpose':purpose,
                                      'local_call_id':idx,'reserved_unix':time.time()})
            write_json(self.ledger,state)
            return idx

    def request(self,messages,purpose):
        previous=list(self.output_dir.glob('call_*_'+purpose))
        if previous:
            if len(previous)!=1:raise ValueError('Ambiguous recorded response')
            folder=previous[0]
            old=json.loads((folder/'request_sanitized.json').read_text())
            if (old['messages']!=self.sanitize(messages) or old['model']!=self.model
                    or old['temperature']!=self.temperature or old['max_tokens']!=self.max_tokens):
                raise ValueError('Frozen API request differs during recovery')
            receipt=json.loads((folder/'usage_receipt.json').read_text()) if (folder/'usage_receipt.json').exists() else {}
            if receipt.get('status')!='valid_json':
                raise MetaResponseError('Previous attempt failed or was interrupted; no automatic retry')
            raw=json.loads((folder/'response_raw.json').read_text())
            return strict_object(raw['choices'][0]['message']['content'])
        try:
            return super().request(messages,purpose)
        except MetaResponseError:
            for folder in self.output_dir.glob('call_*_'+purpose):
                path=folder/'usage_receipt.json'
                receipt=json.loads(path.read_text()) if path.exists() else {}
                kind=receipt.get('error_type')
                if kind in {'AuthenticationError','PermissionDeniedError','NotFoundError','RateLimitError'}:
                    raise RemoteServiceError('Provider configuration/quota failure: '+kind+'; attempt retained') from None
            raise
