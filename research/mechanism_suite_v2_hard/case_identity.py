"""Construction-time coarse question signatures, independent of frozen raw data."""
import hashlib
import re


def template_signature(question):
    value=re.sub(r'\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*',' ENTITY ',question)
    value=re.sub(r'\d+(?:[.,]\d+)*',' NUM ',value).casefold()
    value=re.sub(r'\b(?:is|are|was|were|be|been|being)\b',' BE ',value)
    value=re.sub(r'\b(?:do|does|did)\b',' DO ',value)
    value=re.sub(r'\b(?:has|have|had)\b',' HAVE ',value)
    value=re.sub(r'\b(?:the|a|an)\b',' ',value)
    value=re.sub(r'[^\w\s]',' ',value)
    return ' '.join(value.casefold().split())


def template_hash(question):
    return hashlib.sha256(template_signature(question).encode()).hexdigest()
