# 错误分析：BM25 对比向量检索（前 5 名）

命令：`uv run python -m ragqa.error_analysis --name eval --k 5 --examples 4 --seed 0`

数据来自 `results/eval.questions.jsonl`，共 2000 个问题。
“词面重合度”是问题里的实词（去停用词、词干化后）出现在标准段落里的比例，按问题取平均。

| 类别 | 问题数 | 占比 | 平均词面重合度 | 混合检索前 5 名找到的比例 |
| --- | --- | --- | --- | --- |
| 两者都找到 | 1704 | 0.852 | 0.732 | 0.999 |
| 只有 BM25 找到（BM25 赢） | 155 | 0.077 | 0.673 | 0.903 |
| 只有向量检索找到（向量赢） | 94 | 0.047 | 0.405 | 0.809 |
| 两者都没找到 | 47 | 0.024 | 0.351 | 0.021 |

## 只有 BM25 找到（BM25 赢）：155 个问题里随机抽 4 个

- **问题**：What does the Beroe eat?
  - 标准段落（Ctenophora）：Ctenophores may be abundant during the summer months in some coastal locations, but in other places they are uncommon and difficult to find. In bays where they occur in very high numbers, predation by ctenophores may con…
  - 问题里没出现在标准段落中的词：['eat']
  - bm25：标准段落排第 2 名；它排第 1 的是（Ctenophora）：Almost all ctenophores are predators – there are no vegetarians and only one genus that is partly parasitic. If food is plentiful, they can…
  - dense：标准段落排第 6 名；它排第 1 的是（Ctenophora）：The Beroida, also known as Nuda, have no feeding appendages, but their large pharynx, just inside the large mouth and filling most of the sa…
- **问题**：When did the Wahhabi seized the Grand Mosque in Mecca?
  - 标准段落（1973 oil crisis）：The USSR's invasion of Afghanistan was only one sign of insecurity in the region, also marked by increased American weapons sales, technology, and outright military presence. Saudi Arabia and Iran became increasingly dep…
  - 问题里没出现在标准段落中的词：['seized']
  - bm25：标准段落排第 1 名
  - dense：标准段落排第 7 名；它排第 1 的是（Islamism）："The Islamic State", formerly known as the "Islamic State of Iraq and the Levant" and before that as the "Islamic State of Iraq", (and calle…
- **问题**：Who is the author of the book, "Knowledge and Decisions"?
  - 标准段落（Economic inequality）：In many countries, there is a Gender pay gap in favor of males in the labor market. Several factors other than discrimination may contribute to this gap. On average, women are more likely than men to consider factors oth…
  - 问题里没出现在标准段落中的词：['author']
  - bm25：标准段落排第 1 名
  - dense：标准段落排前 10 名之外；它排第 1 的是（Harvard University）：In 1846, the natural history lectures of Louis Agassiz were acclaimed both in New York and on the campus at Harvard College. Agassiz's appro…
- **问题**：What institution does Robert Barro hail from?
  - 标准段落（Economic inequality）：Research by Harvard economist Robert Barro, found that there is "little overall relation between income inequality and rates of growth and investment". According to work by Barro in 1999 and 2000, high levels of inequali…
  - 问题里没出现在标准段落中的词：['institution', 'hail']
  - bm25：标准段落排第 1 名
  - dense：标准段落排前 10 名之外；它排第 1 的是（Harvard University）：Harvard is a large, highly residential research university. The nominal cost of attendance is high, but the University's large endowment all…

## 只有向量检索找到（向量赢）：94 个问题里随机抽 4 个

- **问题**：One country's authority over a number of others would constitute the original country as what?
  - 标准段落（Imperialism）："The word ‘empire’ comes from the Latin word imperium; for which the closest modern English equivalent would perhaps be ‘sovereignty’, or simply ‘rule’". The greatest distinction of an empire is through the amount of lan…
  - 问题里没出现在标准段落中的词：['one', 'country', 'number', 'constitute', 'original']
  - bm25：标准段落排前 10 名之外；它排第 1 的是（Steam engine）：The historical measure of a steam engine's energy efficiency was its "duty". The concept of duty was first introduced by Watt in order to il…
  - dense：标准段落排第 5 名；它排第 1 的是（Imperialism）：Imperialism is a type of advocacy of empire. Its name originated from the Latin word "imperium", which means to rule over large territories.…
- **问题**：What did the use of steam engines in farming lead to?
  - 标准段落（Steam engine）：Steam engines can be said to have been the moving force behind the Industrial Revolution and saw widespread commercial use driving machinery in factories, mills and mines; powering pumping stations; and propelling transp…
  - 问题里没出现在标准段落中的词：['farming', 'lead']
  - bm25：标准段落排第 8 名；它排第 1 的是（Steam engine）：Although the reciprocating steam engine is no longer in widespread commercial use, various companies are exploring or exploiting the potenti…
  - dense：标准段落排第 1 名
- **问题**：What type/genre of TV show is Doctor Who?
  - 标准段落（Doctor Who）：Doctor Who is a British science-fiction television programme produced by the BBC since 1963. The programme depicts the adventures of the Doctor, a Time Lord—a space and time-travelling humanoid alien. He explores the uni…
  - 问题里没出现在标准段落中的词：['type', 'genre', 'tv', 'show']
  - bm25：标准段落排前 10 名之外；它排第 1 的是（Doctor Who）：The serials The Deadly Assassin and Mawdryn Undead and the 1996 TV film would later establish that a Time Lord can only regenerate 12 times,…
  - dense：标准段落排第 1 名
- **问题**：______ In both liquid and gas form can fastly result in an exlposion.
  - 标准段落（Oxygen）：Concentrated O 2 will allow combustion to proceed rapidly and energetically. Steel pipes and storage vessels used to store and transmit both gaseous and liquid oxygen will act as a fuel; and therefore the design and manu…
  - 问题里没出现在标准段落中的词：['gas', 'form', 'can', 'fastly', 'result', 'exlposion']
  - bm25：标准段落排前 10 名之外；它排第 1 的是（Oxygen）：Oxygen storage methods include high pressure oxygen tanks, cryogenics and chemical compounds. For reasons of economy, oxygen is often transp…
  - dense：标准段落排第 1 名

问题和段落摘自 SQuAD v1.1（CC BY-SA 4.0）。
