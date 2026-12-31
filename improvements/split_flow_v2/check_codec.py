from sonar_loss import *
from sonar_codec import Decoder
token=FrozenSonarTokenLoss('cpu')
codec=Decoder.__new__(Decoder)
codec.model=token.model
codec.tok=NllbTokenizer.from_pretrained(token.path,local_files_only=True)
codec.lang=codec.tok.convert_tokens_to_ids('eng_Latn')
codec.scale=token.scale
print(codec(torch.tensor(np.load(DATA/'valid_emb.npy',mmap_mode='r')[:2])))
