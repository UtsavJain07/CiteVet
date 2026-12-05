"""Reading printed references with the rules parser.

The table holds references printed in the styles found in real reference lists, across
fields, with the title as printed, the first author's family name and the year. The parser may
decline to answer (``None``), but it must never return a wrong value: a wrong title sends the
searches after another work, while a missing one leaves the reference string to search with.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from citevet.extract.rules import (
    MIN_CONFIDENCE,
    ParsedFields,
    author_from_name,
    first_page,
    parse_reference,
    printed_as_chapter,
    printed_with_identifier_only,
    printed_without_title,
)
from citevet.models import Author, Reference


@dataclass(frozen=True, slots=True)
class Case:
    style: str
    raw: str
    title: str | None
    first: str | None
    """Family name of the first author."""
    year: int | None


CASES: tuple[Case, ...] = (
    Case(
        "apa",
        "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521(7553), 436–444. "
        "https://doi.org/10.1038/nature14539",
        "Deep learning",
        "LeCun",
        2015,
    ),
    Case(
        "apa",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, "
        "Ł., & Polosukhin, I. (2017). Attention is all you need. In Advances in Neural "
        "Information Processing Systems (Vol. 30, pp. 5998–6008). Curran Associates.",
        "Attention is all you need",
        "Vaswani",
        2017,
    ),
    Case(
        "apa",
        "Kahneman, D., & Tversky, A. (1979). Prospect theory: An analysis of decision under "
        "risk. Econometrica, 47(2), 263–291. https://doi.org/10.2307/1914185",
        "Prospect theory: An analysis of decision under risk",
        "Kahneman",
        1979,
    ),
    Case(
        "apa",
        "Bandura, A. (1977). Self-efficacy: Toward a unifying theory of behavioral change. "
        "Psychological Review, 84(2), 191–215. https://doi.org/10.1037/0033-295X.84.2.191",
        "Self-efficacy: Toward a unifying theory of behavioral change",
        "Bandura",
        1977,
    ),
    Case(
        "apa",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.",
        "Deep learning",
        "Goodfellow",
        2016,
    ),
    Case(
        "apa",
        "American Psychiatric Association. (2013). Diagnostic and statistical manual of mental "
        "disorders (5th ed.). American Psychiatric Publishing.",
        "Diagnostic and statistical manual of mental disorders",
        "American Psychiatric Association",
        2013,
    ),
    Case(
        "apa",
        "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, "
        "9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735",
        "Long short-term memory",
        "Hochreiter",
        1997,
    ),
    Case(
        "apa",
        "Putnam, R. D. (2000). Bowling alone: The collapse and revival of American community. "
        "Simon & Schuster.",
        "Bowling alone: The collapse and revival of American community",
        "Putnam",
        2000,
    ),
    Case(
        "apa",
        "Doudna, J. A., & Charpentier, E. (2014). The new frontier of genome engineering with "
        "CRISPR-Cas9. Science, 346(6213), Article 1258096. "
        "https://doi.org/10.1126/science.1258096",
        "The new frontier of genome engineering with CRISPR-Cas9",
        "Doudna",
        2014,
    ),
    Case(
        "apa",
        "Ioannidis, J. P. A. (2005). Why most published research findings are false. PLOS "
        "Medicine, 2(8), Article e124. https://doi.org/10.1371/journal.pmed.0020124",
        "Why most published research findings are false",
        "Ioannidis",
        2005,
    ),
    Case(
        "apa",
        "Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, "
        "A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., Krueger, G., "
        "Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., . . . Amodei, "
        "D. (2020). Language models are few-shot learners. In Advances in Neural Information "
        "Processing Systems (Vol. 33, pp. 1877–1901). Curran Associates.",
        "Language models are few-shot learners",
        "Brown",
        2020,
    ),
    Case(
        "apa",
        "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning internal "
        "representations by error propagation. In D. E. Rumelhart & J. L. McClelland (Eds.), "
        "Parallel distributed processing: Explorations in the microstructure of cognition (Vol. "
        "1, pp. 318–362). MIT Press.",
        "Learning internal representations by error propagation",
        "Rumelhart",
        1986,
    ),
    Case(
        "apa",
        "Rockström, J., Steffen, W., Noone, K., Persson, Å., Chapin, F. S., Lambin, E. F., ... "
        "& Foley, J. A. (2009). A safe operating space for humanity. Nature, 461(7263), 472–475.",
        "A safe operating space for humanity",
        "Rockström",
        2009,
    ),
    Case(
        "apa",
        "Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. Journal of "
        "the Royal Statistical Society: Series B (Methodological), 58(1), 267–288.",
        "Regression shrinkage and selection via the lasso",
        "Tibshirani",
        1996,
    ),
    Case(
        "apa",
        "IPCC. (2021). Climate change 2021: The physical science basis. Cambridge University "
        "Press. https://doi.org/10.1017/9781009157896",
        "Climate change 2021: The physical science basis",
        "IPCC",
        2021,
    ),
    Case(
        "apa",
        "Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. "
        "arXiv. https://arxiv.org/abs/2006.11239",
        "Denoising diffusion probabilistic models",
        "Ho",
        2020,
    ),
    Case(
        "apa",
        "Bernanke, B. S., Gertler, M., & Gilchrist, S. (1999). The financial accelerator in a "
        "quantitative business cycle framework. In J. B. Taylor & M. Woodford (Eds.), Handbook "
        "of macroeconomics (Vol. 1, pp. 1341–1393). Elsevier.",
        "The financial accelerator in a quantitative business cycle framework",
        "Bernanke",
        1999,
    ),
    Case(
        "apa",
        "Hinton, G. E. (1978). Relaxation and its role in vision [Doctoral dissertation, "
        "University of Edinburgh]. Edinburgh Research Archive.",
        "Relaxation and its role in vision",
        "Hinton",
        1978,
    ),
    Case(
        "apa",
        "Bastian, H. (2019, March 5). Bad research rising: The 7th Olympiad of research on "
        "biomedical publication. Absolutely Maybe. "
        "https://absolutelymaybe.plos.org/2019/03/05/bad-research-rising/",
        "Bad research rising: The 7th Olympiad of research on biomedical publication",
        "Bastian",
        2019,
    ),
    Case(
        "apa",
        "Silver, D., Schrittwieser, J., Simonyan, K., Antonoglou, I., Huang, A., Guez, A., "
        "Hubert, T., Baker, L., Lai, M., Bolton, A., Chen, Y., Lillicrap, T., Hui, F., Sifre, "
        "L., van den Driessche, G., Graepel, T., & Hassabis, D. (2017). Mastering the game of "
        "Go without human knowledge. Nature, 550(7676), 354–359.",
        "Mastering the game of Go without human knowledge",
        "Silver",
        2017,
    ),
    Case(
        "apa",
        "Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word "
        "representations in vector space. In Proceedings of the International Conference on "
        "Learning Representations (ICLR).",
        "Efficient estimation of word representations in vector space",
        "Mikolov",
        2013,
    ),
    Case(
        "apa",
        "Russell, S., & Norvig, P. (2021). Artificial intelligence: A modern approach (4th "
        "ed.). Pearson.",
        "Artificial intelligence: A modern approach",
        "Russell",
        2021,
    ),
    Case(
        "apa",
        "Tversky, A., & Kahneman, D. (1974). Judgment under uncertainty: Heuristics and biases. "
        "Science, 185(4157), 1124–1131.",
        "Judgment under uncertainty: Heuristics and biases",
        "Tversky",
        1974,
    ),
    Case(
        "apa",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., "
        "Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., "
        "Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine "
        "learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Scikit-learn: Machine learning in Python",
        "Pedregosa",
        2011,
    ),
    Case(
        "apa",
        "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A "
        "large-scale hierarchical image database. In 2009 IEEE Conference on Computer Vision "
        "and Pattern Recognition (pp. 248–255). IEEE.",
        "ImageNet: A large-scale hierarchical image database",
        "Deng",
        2009,
    ),
    Case(
        "apa",
        "Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., dos Santos Costa, "
        "A., Fazel-Zarandi, M., Sercu, T., Candido, S., & Rives, A. (2022). Language models of "
        "protein sequences at the scale of evolution enable accurate structure prediction. "
        "bioRxiv. https://doi.org/10.1101/2022.07.20.500902",
        "Language models of protein sequences at the scale of evolution enable accurate "
        "structure prediction",
        "Lin",
        2022,
    ),
    Case(
        "apa",
        "Stigler, S. M. (1983). Who discovered Bayes's theorem? The American Statistician, "
        "37(4a), 290–296.",
        "Who discovered Bayes's theorem?",
        "Stigler",
        1983,
    ),
    Case(
        "chicago",
        "Kuhn, Thomas S. 1962. The Structure of Scientific Revolutions. Chicago: University of "
        "Chicago Press.",
        "The Structure of Scientific Revolutions",
        "Kuhn",
        1962,
    ),
    Case(
        "chicago",
        "Granovetter, Mark S. 1973. “The Strength of Weak Ties.” American Journal of Sociology "
        "78 (6): 1360–80.",
        "The Strength of Weak Ties",
        "Granovetter",
        1973,
    ),
    Case(
        "chicago",
        "Acemoglu, Daron, and James A. Robinson. 2012. Why Nations Fail: The Origins of Power, "
        "Prosperity, and Poverty. New York: Crown Business.",
        "Why Nations Fail: The Origins of Power, Prosperity, and Poverty",
        "Acemoglu",
        2012,
    ),
    Case(
        "chicago",
        "Akerlof, George A. 1970. “The Market for ‘Lemons’: Quality Uncertainty and the Market "
        "Mechanism.” Quarterly Journal of Economics 84 (3): 488–500. "
        "https://doi.org/10.2307/1879431.",
        "The Market for ‘Lemons’: Quality Uncertainty and the Market Mechanism",
        "Akerlof",
        1970,
    ),
    Case(
        "chicago",
        "Anderson, Benedict. 1983. Imagined Communities: Reflections on the Origin and Spread "
        "of Nationalism. London: Verso.",
        "Imagined Communities: Reflections on the Origin and Spread of Nationalism",
        "Anderson",
        1983,
    ),
    Case(
        "chicago",
        "Ostrom, Elinor. 1990. Governing the Commons: The Evolution of Institutions for "
        "Collective Action. Cambridge: Cambridge University Press.",
        "Governing the Commons: The Evolution of Institutions for Collective Action",
        "Ostrom",
        1990,
    ),
    Case(
        "chicago",
        "Mian, Atif, and Amir Sufi. 2014. House of Debt. Chicago: University of Chicago Press.",
        "House of Debt",
        "Mian",
        2014,
    ),
    Case(
        "chicago",
        "Efron, B. 1979. “Bootstrap Methods: Another Look at the Jackknife.” Annals of "
        "Statistics 7 (1): 1–26.",
        "Bootstrap Methods: Another Look at the Jackknife",
        "Efron",
        1979,
    ),
    Case(
        "chicago",
        "Piketty, Thomas. 2014. Capital in the Twenty-First Century. Translated by Arthur "
        "Goldhammer. Cambridge, MA: Belknap Press.",
        "Capital in the Twenty-First Century",
        "Piketty",
        2014,
    ),
    Case(
        "chicago",
        "Coase, R. H. 1937. “The Nature of the Firm.” Economica 4 (16): 386–405.",
        "The Nature of the Firm",
        "Coase",
        1937,
    ),
    Case(
        "chicago",
        "Card, David, and Alan B. Krueger. 1994. “Minimum Wages and Employment: A Case Study of "
        "the Fast-Food Industry in New Jersey and Pennsylvania.” American Economic Review 84 "
        "(4): 772–93.",
        "Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New Jersey and "
        "Pennsylvania",
        "Card",
        1994,
    ),
    Case(
        "chicago-notes",
        "Hardin, Garrett. “The Tragedy of the Commons.” Science 162, no. 3859 (1968): 1243–48.",
        "The Tragedy of the Commons",
        "Hardin",
        1968,
    ),
    Case(
        "chicago-notes",
        "Morrison, Toni. Beloved. New York: Alfred A. Knopf, 1987.",
        "Beloved",
        "Morrison",
        1987,
    ),
    Case(
        "chicago-notes",
        "Foucault, Michel. Discipline and Punish: The Birth of the Prison. Translated by Alan "
        "Sheridan. New York: Vintage Books, 1995.",
        "Discipline and Punish: The Birth of the Prison",
        "Foucault",
        1995,
    ),
    Case(
        "mla",
        "Said, Edward W. Orientalism. Pantheon Books, 1978.",
        "Orientalism",
        "Said",
        1978,
    ),
    Case(
        "mla",
        "Tannen, Deborah. “The Power of Talk: Who Gets Heard and Why.” Harvard Business Review, "
        "vol. 73, no. 5, 1995, pp. 138–48.",
        "The Power of Talk: Who Gets Heard and Why",
        "Tannen",
        1995,
    ),
    Case(
        "mla",
        "Gilbert, Sandra M., and Susan Gubar. The Madwoman in the Attic: The Woman Writer and "
        "the Nineteenth-Century Literary Imagination. Yale University Press, 1979.",
        "The Madwoman in the Attic: The Woman Writer and the Nineteenth-Century Literary "
        "Imagination",
        "Gilbert",
        1979,
    ),
    Case(
        "mla",
        "Woolf, Virginia. A Room of One's Own. Hogarth Press, 1929.",
        "A Room of One's Own",
        "Woolf",
        1929,
    ),
    Case(
        "ieee",
        "[1] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image "
        "recognition,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2016, "
        "pp. 770–778.",
        "Deep residual learning for image recognition",
        "He",
        2016,
    ),
    Case(
        "ieee",
        "[2] S. Ren, K. He, R. Girshick, and J. Sun, “Faster R-CNN: Towards real-time object "
        "detection with region proposal networks,” IEEE Trans. Pattern Anal. Mach. Intell., "
        "vol. 39, no. 6, pp. 1137–1149, Jun. 2017, doi: 10.1109/TPAMI.2016.2577031.",
        "Faster R-CNN: Towards real-time object detection with region proposal networks",
        "Ren",
        2017,
    ),
    Case(
        "ieee",
        '[3] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep '
        'convolutional neural networks," in Advances in Neural Information Processing Systems, '
        "vol. 25, 2012, pp. 1097–1105.",
        "ImageNet classification with deep convolutional neural networks",
        "Krizhevsky",
        2012,
    ),
    Case(
        "ieee",
        "[4] C. E. Shannon, “A mathematical theory of communication,” Bell Syst. Tech. J., vol. "
        "27, no. 3, pp. 379–423, Jul. 1948.",
        "A mathematical theory of communication",
        "Shannon",
        1948,
    ),
    Case(
        "ieee",
        "[5] A. Vaswani et al., “Attention is all you need,” in Proc. 31st Int. Conf. Neural "
        "Inf. Process. Syst., 2017, pp. 6000–6010.",
        "Attention is all you need",
        "Vaswani",
        2017,
    ),
    Case(
        "ieee",
        "[6] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, "
        "real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., 2016, "
        "pp. 779–788.",
        "You only look once: Unified, real-time object detection",
        "Redmon",
        2016,
    ),
    Case(
        "ieee",
        "[7] D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in Proc. "
        "Int. Conf. Learn. Represent. (ICLR), 2015. [Online]. Available: "
        "https://arxiv.org/abs/1412.6980",
        "Adam: A method for stochastic optimization",
        "Kingma",
        2015,
    ),
    Case(
        "ieee",
        "[8] R. E. Kalman, “A new approach to linear filtering and prediction problems,” J. "
        "Basic Eng., vol. 82, no. 1, pp. 35–45, 1960.",
        "A new approach to linear filtering and prediction problems",
        "Kalman",
        1960,
    ),
    Case(
        "ieee",
        "[9] Y. Bengio, P. Simard, and P. Frasconi, “Learning long-term dependencies with "
        "gradient descent is difficult,” IEEE Trans. Neural Netw., vol. 5, no. 2, pp. 157–166, "
        "Mar. 1994.",
        "Learning long-term dependencies with gradient descent is difficult",
        "Bengio",
        1994,
    ),
    Case(
        "ieee",
        "[10] B. P. Abbott et al. (LIGO Scientific Collaboration and Virgo Collaboration), "
        "“Observation of gravitational waves from a binary black hole merger,” Phys. Rev. "
        "Lett., vol. 116, no. 6, Art. no. 061102, Feb. 2016.",
        "Observation of gravitational waves from a binary black hole merger",
        "Abbott",
        2016,
    ),
    Case(
        "ieee",
        "[11] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for "
        "biomedical image segmentation,” in Medical Image Computing and Computer-Assisted "
        "Intervention – MICCAI 2015 (Lecture Notes in Computer Science, vol. 9351), N. Navab, "
        "J. Hornegger, W. M. Wells, and A. F. Frangi, Eds. Cham, Switzerland: Springer, 2015, "
        "pp. 234–241.",
        "U-Net: Convolutional networks for biomedical image segmentation",
        "Ronneberger",
        2015,
    ),
    Case(
        "ieee",
        "[12] Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, "
        "Sherjil Ozair, Aaron Courville, and Yoshua Bengio, “Generative adversarial nets,” in "
        "Advances in Neural Information Processing Systems 27, 2014, pp. 2672–2680.",
        "Generative adversarial nets",
        "Goodfellow",
        2014,
    ),
    Case(
        "ieee",
        "[14] T. Mikolov, I. Sutskever, K. Chen, G. S. Corrado, and J. Dean, “Distributed "
        "representations of words and phrases and their compositionality,” in Proc. Adv. Neural "
        "Inf. Process. Syst., 2013, pp. 3111–3119.",
        "Distributed representations of words and phrases and their compositionality",
        "Mikolov",
        2013,
    ),
    Case(
        "ieee",
        "[21] G. Hinton et al., “Deep neural networks for acoustic modeling in speech "
        "recognition: The shared views of four research groups,” IEEE Signal Process. Mag., "
        "vol. 29, no. 6, pp. 82–97, Nov. 2012.",
        "Deep neural networks for acoustic modeling in speech recognition: The shared views of "
        "four research groups",
        "Hinton",
        2012,
    ),
    Case(
        "ieee",
        "[3] R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction, 2nd ed. "
        "Cambridge, MA, USA: MIT Press, 2018.",
        "Reinforcement Learning: An Introduction",
        "Sutton",
        2018,
    ),
    Case(
        "acm",
        "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. "
        "Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is All you Need. In "
        "Advances in Neural Information Processing Systems 30. Curran Associates, Inc., "
        "5998–6008.",
        "Attention is All you Need",
        "Vaswani",
        2017,
    ),
    Case(
        "acm",
        "Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg S. Corrado, and Jeff Dean. 2013. "
        "Distributed Representations of Words and Phrases and their Compositionality. In "
        "Advances in Neural Information Processing Systems 26. 3111–3119.",
        "Distributed Representations of Words and Phrases and their Compositionality",
        "Mikolov",
        2013,
    ),
    Case(
        "acm",
        "Jeffrey Dean and Sanjay Ghemawat. 2008. MapReduce: Simplified Data Processing on Large "
        "Clusters. Commun. ACM 51, 1 (Jan. 2008), 107–113. "
        "https://doi.org/10.1145/1327452.1327492",
        "MapReduce: Simplified Data Processing on Large Clusters",
        "Dean",
        2008,
    ),
    Case(
        "acm",
        "Leslie Lamport. 1978. Time, Clocks, and the Ordering of Events in a Distributed "
        "System. Commun. ACM 21, 7 (July 1978), 558–565.",
        "Time, Clocks, and the Ordering of Events in a Distributed System",
        "Lamport",
        1978,
    ),
    Case(
        "acm",
        "Tianqi Chen and Carlos Guestrin. 2016. XGBoost: A Scalable Tree Boosting System. In "
        "Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and "
        "Data Mining (KDD '16). Association for Computing Machinery, New York, NY, USA, 785–794.",
        "XGBoost: A Scalable Tree Boosting System",
        "Chen",
        2016,
    ),
    Case(
        "acm",
        "Yoshua Bengio, Réjean Ducharme, Pascal Vincent, and Christian Janvin. 2003. A Neural "
        "Probabilistic Language Model. J. Mach. Learn. Res. 3 (2003), 1137–1155.",
        "A Neural Probabilistic Language Model",
        "Bengio",
        2003,
    ),
    Case(
        "acm",
        "Sergey Brin and Lawrence Page. 1998. The anatomy of a large-scale hypertextual Web "
        "search engine. Computer Networks and ISDN Systems 30, 1 (1998), 107–117.",
        "The anatomy of a large-scale hypertextual Web search engine",
        "Brin",
        1998,
    ),
    Case(
        "vancouver",
        "Wang D, Hu B, Hu C, Zhu F, Liu X, Zhang J, et al. Clinical characteristics of 138 "
        "hospitalized patients with 2019 novel coronavirus-infected pneumonia in Wuhan, China. "
        "JAMA. 2020;323(11):1061-9.",
        "Clinical characteristics of 138 hospitalized patients with 2019 novel "
        "coronavirus-infected pneumonia in Wuhan, China",
        "Wang",
        2020,
    ),
    Case(
        "vancouver",
        "Huang C, Wang Y, Li X, Ren L, Zhao J, Hu Y, et al. Clinical features of patients "
        "infected with 2019 novel coronavirus in Wuhan, China. Lancet. 2020;395(10223):497-506.",
        "Clinical features of patients infected with 2019 novel coronavirus in Wuhan, China",
        "Huang",
        2020,
    ),
    Case(
        "vancouver",
        "Polack FP, Thomas SJ, Kitchin N, Absalon J, Gurtman A, Lockhart S, et al. Safety and "
        "efficacy of the BNT162b2 mRNA Covid-19 vaccine. N Engl J Med. 2020;383(27):2603-15.",
        "Safety and efficacy of the BNT162b2 mRNA Covid-19 vaccine",
        "Polack",
        2020,
    ),
    Case(
        "vancouver",
        "Topol EJ. High-performance medicine: the convergence of human and artificial "
        "intelligence. Nat Med. 2019;25(1):44-56.",
        "High-performance medicine: the convergence of human and artificial intelligence",
        "Topol",
        2019,
    ),
    Case(
        "vancouver",
        "Esteva A, Kuprel B, Novoa RA, Ko J, Swetter SM, Blau HM, et al. Dermatologist-level "
        "classification of skin cancer with deep neural networks. Nature. 2017 Feb "
        "2;542(7639):115-8.",
        "Dermatologist-level classification of skin cancer with deep neural networks",
        "Esteva",
        2017,
    ),
    Case(
        "vancouver",
        "Sackett DL, Rosenberg WM, Gray JA, Haynes RB, Richardson WS. Evidence based medicine: "
        "what it is and what it isn't. BMJ. 1996;312(7023):71-2.",
        "Evidence based medicine: what it is and what it isn't",
        "Sackett",
        1996,
    ),
    Case(
        "vancouver",
        "World Health Organization. Global tuberculosis report 2023. Geneva: World Health "
        "Organization; 2023.",
        "Global tuberculosis report 2023",
        "World Health Organization",
        2023,
    ),
    Case(
        "vancouver",
        "Ioannidis JPA. Why most published research findings are false. PLoS Med. 2005;2(8):e124.",
        "Why most published research findings are false",
        "Ioannidis",
        2005,
    ),
    Case(
        "vancouver",
        "Zhou P, Yang XL, Wang XG, Hu B, Zhang L, Zhang W, et al. A pneumonia outbreak "
        "associated with a new coronavirus of probable bat origin. Nature. 2020;579(7798):270-3.",
        "A pneumonia outbreak associated with a new coronavirus of probable bat origin",
        "Zhou",
        2020,
    ),
    Case(
        "vancouver",
        "Baden LR, El Sahly HM, Essink B, Kotloff K, Frey S, Novak R, et al. Efficacy and "
        "safety of the mRNA-1273 SARS-CoV-2 vaccine. N Engl J Med. 2021;384(5):403-16.",
        "Efficacy and safety of the mRNA-1273 SARS-CoV-2 vaccine",
        "Baden",
        2021,
    ),
    Case(
        "ama",
        "Gulshan V, Peng L, Coram M, et al. Development and validation of a deep learning "
        "algorithm for detection of diabetic retinopathy in retinal fundus photographs. JAMA. "
        "2016;316(22):2402-2410. doi:10.1001/jama.2016.17216",
        "Development and validation of a deep learning algorithm for detection of diabetic "
        "retinopathy in retinal fundus photographs",
        "Gulshan",
        2016,
    ),
    Case(
        "ama",
        "Rajkomar A, Dean J, Kohane I. Machine learning in medicine. N Engl J Med. "
        "2019;380(14):1347-1358. doi:10.1056/NEJMra1814259",
        "Machine learning in medicine",
        "Rajkomar",
        2019,
    ),
    Case(
        "nature",
        "Jumper, J. et al. Highly accurate protein structure prediction with AlphaFold. Nature "
        "596, 583–589 (2021).",
        "Highly accurate protein structure prediction with AlphaFold",
        "Jumper",
        2021,
    ),
    Case(
        "nature",
        "Silver, D. et al. Mastering the game of Go with deep neural networks and tree search. "
        "Nature 529, 484–489 (2016).",
        "Mastering the game of Go with deep neural networks and tree search",
        "Silver",
        2016,
    ),
    Case(
        "nature",
        "He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image recognition. In "
        "Proc. IEEE Conference on Computer Vision and Pattern Recognition 770–778 (IEEE, 2016).",
        "Deep residual learning for image recognition",
        "He",
        2016,
    ),
    Case(
        "nature",
        "Watson, J. D. & Crick, F. H. C. Molecular structure of nucleic acids: a structure for "
        "deoxyribose nucleic acid. Nature 171, 737–738 (1953).",
        "Molecular structure of nucleic acids: a structure for deoxyribose nucleic acid",
        "Watson",
        1953,
    ),
    Case(
        "nature",
        "Novoselov, K. S. et al. Electric field effect in atomically thin carbon films. Science "
        "306, 666–669 (2004).",
        "Electric field effect in atomically thin carbon films",
        "Novoselov",
        2004,
    ),
    Case(
        "nature",
        "Mnih, V. et al. Human-level control through deep reinforcement learning. Nature 518, "
        "529–533 (2015).",
        "Human-level control through deep reinforcement learning",
        "Mnih",
        2015,
    ),
    Case(
        "nature",
        "Krizhevsky, A., Sutskever, I. & Hinton, G. E. ImageNet classification with deep "
        "convolutional neural networks. Commun. ACM 60, 84–90 (2017).",
        "ImageNet classification with deep convolutional neural networks",
        "Krizhevsky",
        2017,
    ),
    Case(
        "nature",
        "Senior, A. W. et al. Improved protein structure prediction using potentials from deep "
        "learning. Nature 577, 706–710 (2020).",
        "Improved protein structure prediction using potentials from deep learning",
        "Senior",
        2020,
    ),
    Case(
        "natbib",
        "Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training "
        "of deep bidirectional transformers for language understanding. In Proceedings of the "
        "2019 Conference of the North American Chapter of the Association for Computational "
        "Linguistics: Human Language Technologies, pages 4171–4186, 2019.",
        "BERT: Pre-training of deep bidirectional transformers for language understanding",
        "Devlin",
        2019,
    ),
    Case(
        "natbib",
        "Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In "
        "International Conference on Learning Representations, 2015.",
        "Adam: A method for stochastic optimization",
        "Kingma",
        2015,
    ),
    Case(
        "natbib",
        "Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan "
        "Salakhutdinov. Dropout: A simple way to prevent neural networks from overfitting. "
        "Journal of Machine Learning Research, 15(1):1929–1958, 2014.",
        "Dropout: A simple way to prevent neural networks from overfitting",
        "Srivastava",
        2014,
    ),
    Case(
        "natbib",
        "Laurens van der Maaten and Geoffrey Hinton. Visualizing data using t-SNE. Journal of "
        "Machine Learning Research, 9(Nov):2579–2605, 2008.",
        "Visualizing data using t-SNE",
        "van der Maaten",
        2008,
    ),
    Case(
        "natbib",
        "K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. In "
        "CVPR, pages 770–778, 2016.",
        "Deep residual learning for image recognition",
        "He",
        2016,
    ),
    Case(
        "natbib",
        "Alex Krizhevsky. Learning multiple layers of features from tiny images. Technical "
        "report, University of Toronto, 2009.",
        "Learning multiple layers of features from tiny images",
        "Krizhevsky",
        2009,
    ),
    Case(
        "natbib",
        "Christopher M. Bishop. Pattern Recognition and Machine Learning. Springer, 2006.",
        "Pattern Recognition and Machine Learning",
        "Bishop",
        2006,
    ),
    Case(
        "natbib",
        "[GBC16] Ian Goodfellow, Yoshua Bengio, and Aaron Courville. Deep Learning. MIT Press, "
        "2016.",
        "Deep Learning",
        "Goodfellow",
        2016,
    ),
    Case(
        "natbib",
        "Ilya Sutskever, Oriol Vinyals, and Quoc V. Le. Sequence to sequence learning with "
        "neural networks. In Advances in Neural Information Processing Systems, pages "
        "3104–3112, 2014.",
        "Sequence to sequence learning with neural networks",
        "Sutskever",
        2014,
    ),
    Case(
        "natbib",
        "Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, Daan "
        "Wierstra, and Martin Riedmiller. Playing Atari with deep reinforcement learning. arXiv "
        "preprint arXiv:1312.5602, 2013.",
        "Playing Atari with deep reinforcement learning",
        "Mnih",
        2013,
    ),
    Case(
        "natbib",
        "D. Bahdanau, K. Cho, and Y. Bengio. Neural machine translation by jointly learning to "
        "align and translate. In ICLR, 2015.",
        "Neural machine translation by jointly learning to align and translate",
        "Bahdanau",
        2015,
    ),
    Case(
        "natbib",
        "Ilya Sutskever. Training recurrent neural networks. PhD thesis, University of Toronto, "
        "2013.",
        "Training recurrent neural networks",
        "Sutskever",
        2013,
    ),
    Case(
        "arxiv",
        "Tom B. Brown, Benjamin Mann, Nick Ryder, et al. Language models are few-shot learners. "
        "arXiv preprint arXiv:2005.14165, 2020.",
        "Language models are few-shot learners",
        "Brown",
        2020,
    ),
    Case(
        "arxiv",
        "Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, "
        "Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. "
        "LLaMA: Open and efficient foundation language models. arXiv preprint arXiv:2302.13971, "
        "2023.",
        "LLaMA: Open and efficient foundation language models",
        "Touvron",
        2023,
    ),
    Case(
        "arxiv",
        "Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, "
        "Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural "
        "language models. CoRR, abs/2001.08361, 2020.",
        "Scaling laws for neural language models",
        "Kaplan",
        2020,
    ),
    Case(
        "arxiv",
        "Wei, J. et al. Chain-of-thought prompting elicits reasoning in large language models. "
        "Preprint at https://arxiv.org/abs/2201.11903 (2022).",
        "Chain-of-thought prompting elicits reasoning in large language models",
        "Wei",
        2022,
    ),
    Case(
        "arxiv",
        "Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., "
        "Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning "
        "transferable visual models from natural language supervision. arXiv:2103.00020.",
        "Learning transferable visual models from natural language supervision",
        "Radford",
        2021,
    ),
    Case(
        "arxiv",
        "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, "
        "Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, "
        "et al. An image is worth 16x16 words: Transformers for image recognition at scale. "
        "arXiv preprint arXiv:2010.11929, 2020.",
        "An image is worth 16x16 words: Transformers for image recognition at scale",
        "Dosovitskiy",
        2020,
    ),
    Case(
        "harvard",
        "Porter, M.E. (1985) Competitive advantage: creating and sustaining superior "
        "performance. New York: Free Press.",
        "Competitive advantage: creating and sustaining superior performance",
        "Porter",
        1985,
    ),
    Case(
        "harvard",
        "Voogt, J.A. and Oke, T.R. (2003) 'Thermal remote sensing of urban climates', Remote "
        "Sensing of Environment, 86(3), pp. 370–384.",
        "Thermal remote sensing of urban climates",
        "Voogt",
        2003,
    ),
    Case(
        "harvard",
        "Barney, J. (1991) 'Firm resources and sustained competitive advantage', Journal of "
        "Management, 17(1), pp. 99–120.",
        "Firm resources and sustained competitive advantage",
        "Barney",
        1991,
    ),
    Case(
        "harvard",
        "Krizhevsky, A., Sutskever, I. and Hinton, G.E., 2017. ImageNet classification with "
        "deep convolutional neural networks. Communications of the ACM, 60(6), pp.84-90.",
        "ImageNet classification with deep convolutional neural networks",
        "Krizhevsky",
        2017,
    ),
    Case(
        "harvard",
        "Hofstede, G. (2001) Culture's consequences: comparing values, behaviors, institutions "
        "and organizations across nations. 2nd edn. Thousand Oaks, CA: Sage.",
        "Culture's consequences: comparing values, behaviors, institutions and organizations "
        "across nations",
        "Hofstede",
        2001,
    ),
    Case(
        "harvard",
        "Teece, D.J., Pisano, G. and Shuen, A. (1997) 'Dynamic capabilities and strategic "
        "management', Strategic Management Journal, 18(7), pp. 509–533.",
        "Dynamic capabilities and strategic management",
        "Teece",
        1997,
    ),
    Case(
        "lncs",
        "Ronneberger, O., Fischer, P., Brox, T.: U-Net: Convolutional networks for biomedical "
        "image segmentation. In: Navab, N., Hornegger, J., Wells, W.M., Frangi, A.F. (eds.) "
        "MICCAI 2015. LNCS, vol. 9351, pp. 234–241. Springer, Cham (2015)",
        "U-Net: Convolutional networks for biomedical image segmentation",
        "Ronneberger",
        2015,
    ),
    Case(
        "lncs",
        "Lowe, D.G.: Distinctive image features from scale-invariant keypoints. Int. J. Comput. "
        "Vision 60(2), 91–110 (2004)",
        "Distinctive image features from scale-invariant keypoints",
        "Lowe",
        2004,
    ),
    Case(
        "lncs",
        "Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, "
        "T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., Houlsby, N.: An "
        "image is worth 16x16 words: Transformers for image recognition at scale. In: "
        "International Conference on Learning Representations (2021)",
        "An image is worth 16x16 words: Transformers for image recognition at scale",
        "Dosovitskiy",
        2021,
    ),
    Case(
        "lncs",
        "Mikolov, T., Karafiát, M., Burget, L., Černocký, J., Khudanpur, S.: Recurrent neural "
        "network based language model. In: Interspeech 2010, pp. 1045–1048 (2010)",
        "Recurrent neural network based language model",
        "Mikolov",
        2010,
    ),
    Case(
        "springer",
        "Breiman L (2001) Random forests. Mach Learn 45(1):5–32",
        "Random forests",
        "Breiman",
        2001,
    ),
    Case(
        "springer",
        "Vaswani A, Shazeer N, Parmar N, et al (2017) Attention is all you need. In: Advances "
        "in neural information processing systems. pp 5998–6008",
        "Attention is all you need",
        "Vaswani",
        2017,
    ),
    Case(
        "elsevier",
        "[12] A. Krizhevsky, I. Sutskever, G.E. Hinton, ImageNet classification with deep "
        "convolutional neural networks, Commun. ACM 60 (2017) 84–90.",
        "ImageNet classification with deep convolutional neural networks",
        "Krizhevsky",
        2017,
    ),
    Case(
        "elsevier",
        "[3] L. Breiman, Random forests, Mach. Learn. 45 (2001) 5–32.",
        "Random forests",
        "Breiman",
        2001,
    ),
    Case(
        "elsevier",
        "[7] S. Hochreiter, J. Schmidhuber, Long short-term memory, Neural Comput. 9 (8) (1997) "
        "1735–1780.",
        "Long short-term memory",
        "Hochreiter",
        1997,
    ),
    Case(
        "elsevier",
        "[15] J. Schmidhuber, Deep learning in neural networks: An overview, Neural Netw. 61 "
        "(2015) 85–117.",
        "Deep learning in neural networks: An overview",
        "Schmidhuber",
        2015,
    ),
    Case(
        "acs",
        "Becke, A. D. Density-functional thermochemistry. III. The role of exact exchange. J. "
        "Chem. Phys. 1993, 98, 5648–5652.",
        "Density-functional thermochemistry. III. The role of exact exchange",
        "Becke",
        1993,
    ),
    Case(
        "acs",
        "Perdew, J. P.; Burke, K.; Ernzerhof, M. Generalized Gradient Approximation Made "
        "Simple. Phys. Rev. Lett. 1996, 77, 3865–3868.",
        "Generalized Gradient Approximation Made Simple",
        "Perdew",
        1996,
    ),
    Case(
        "acs",
        "Jumper, J.; Evans, R.; Pritzel, A.; Green, T.; Figurnov, M.; Ronneberger, O.; "
        "Tunyasuvunakool, K.; Bates, R.; Žídek, A.; Potapenko, A.; et al. Highly Accurate "
        "Protein Structure Prediction with AlphaFold. Nature 2021, 596, 583–589.",
        "Highly Accurate Protein Structure Prediction with AlphaFold",
        "Jumper",
        2021,
    ),
    Case(
        "aps",
        "A. Einstein, B. Podolsky, and N. Rosen, Can quantum-mechanical description of physical "
        "reality be considered complete?, Phys. Rev. 47, 777 (1935).",
        "Can quantum-mechanical description of physical reality be considered complete?",
        "Einstein",
        1935,
    ),
    Case(
        "aps",
        "S. Weinberg, A model of leptons, Phys. Rev. Lett. 19, 1264 (1967).",
        "A model of leptons",
        "Weinberg",
        1967,
    ),
    Case(
        "aps",
        "P. W. Anderson, More is different, Science 177, 393 (1972).",
        "More is different",
        "Anderson",
        1972,
    ),
    Case(
        "aps-book",
        "N. W. Ashcroft and N. D. Mermin, Solid State Physics (Holt, Rinehart and Winston, New "
        "York, 1976).",
        "Solid State Physics",
        "Ashcroft",
        1976,
    ),
    Case(
        "aps-book",
        "C. Kittel, Introduction to Solid State Physics, 8th ed. (Wiley, New York, 2005).",
        "Introduction to Solid State Physics",
        "Kittel",
        2005,
    ),
    Case(
        "ams",
        "J. Nash, Non-cooperative games, Ann. of Math. (2) 54 (1951), 286–295.",
        "Non-cooperative games",
        "Nash",
        1951,
    ),
    Case(
        "ams",
        "A. M. Turing, On computable numbers, with an application to the Entscheidungsproblem, "
        "Proc. London Math. Soc. (2) 42 (1937), 230–265.",
        "On computable numbers, with an application to the Entscheidungsproblem",
        "Turing",
        1937,
    ),
    Case(
        "ams",
        "C. E. Shannon, Communication theory of secrecy systems, Bell System Tech. J. 28 "
        "(1949), 656–715.",
        "Communication theory of secrecy systems",
        "Shannon",
        1949,
    ),
    Case(
        "none",
        "See the documentation at https://pytorch.org/docs/stable/index.html",
        None,
        None,
        None,
    ),
    Case(
        "none",
        "Ibid., p. 45.",
        None,
        None,
        None,
    ),
    Case(
        "none",
        "Personal communication with the author, March 2020.",
        None,
        None,
        None,
    ),
    Case(
        "none",
        "Available at: www.example.com (accessed 3 March 2021).",
        None,
        None,
        None,
    ),
    Case(
        "none",
        "Smith 2019",
        None,
        "Smith",
        2019,
    ),
    Case(
        "title-first",
        "Deep Learning. Nature 521, 436–444 (2015).",
        "Deep Learning",
        None,
        2015,
    ),
    Case(
        "apa-web",
        "World Health Organization. (2023, January 10). Coronavirus disease (COVID-19) "
        "pandemic. https://www.who.int/emergencies/diseases/novel-coronavirus-2019",
        "Coronavirus disease (COVID-19) pandemic",
        "World Health Organization",
        2023,
    ),
    Case(
        "apa-org",
        "National Academies of Sciences, Engineering, and Medicine. (2019). Reproducibility and "
        "replicability in science. The National Academies Press. https://doi.org/10.17226/25303",
        "Reproducibility and replicability in science",
        "National Academies of Sciences, Engineering, and Medicine",
        2019,
    ),
    Case(
        "standard",
        "ISO/IEC 27001:2022. Information security, cybersecurity and privacy protection — "
        "Information security management systems — Requirements. International Organization for "
        "Standardization, Geneva.",
        "Information security, cybersecurity and privacy protection — Information security "
        "management systems — Requirements",
        None,
        2022,
    ),
)


def _first(parsed: ParsedFields) -> str | None:
    return parsed.authors[0].family if parsed.authors else None


@pytest.mark.parametrize("case", CASES, ids=[f"{i:03d}-{c.style}" for i, c in enumerate(CASES)])
def test_no_field_is_ever_misread(case: Case) -> None:
    parsed = parse_reference(case.raw)
    assert parsed.title in (case.title, None)
    assert _first(parsed) in (case.first, None)
    assert parsed.year in (case.year, None)


def test_the_table_is_large_and_its_titles_are_printed_as_given() -> None:
    assert len(CASES) >= 60
    assert len({case.style for case in CASES}) >= 15
    for case in CASES:
        assert case.title is None or case.title in case.raw, case.raw


def test_nearly_every_reference_in_the_table_is_read() -> None:
    parsed = [parse_reference(case.raw) for case in CASES]
    total = len(CASES)
    titles = sum(p.title == case.title for p, case in zip(parsed, CASES, strict=True))
    firsts = sum(_first(p) == case.first for p, case in zip(parsed, CASES, strict=True))
    years = sum(p.year == case.year for p, case in zip(parsed, CASES, strict=True))
    assert titles / total >= 0.95
    assert firsts / total >= 0.95
    assert years / total >= 0.95


def test_a_returned_title_comes_with_enough_confidence() -> None:
    for case in CASES:
        parsed = parse_reference(case.raw)
        if parsed.title is not None:
            assert parsed.confidence >= MIN_CONFIDENCE
            assert parsed.title in case.raw


# --- references printed without a title -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Untitled:
    style: str
    raw: str
    first: str
    """Family name of the first author."""
    year: int
    venue: str
    volume: str
    page: str
    """First page or article number."""
    truncated: bool = False


UNTITLED: tuple[Untitled, ...] = (
    Untitled(
        "aps",
        "K. S. Novoselov, A. K. Geim, S. V. Morozov, D. Jiang, Y. Zhang, S. V. Dubonos, I. V. "
        "Grigorieva, and A. A. Firsov, Science 306, 666 (2004).",
        "Novoselov",
        2004,
        "Science",
        "306",
        "666",
    ),
    Untitled(
        "aps",
        "A. Einstein, Ann. Phys. 17, 891 (1905).",
        "Einstein",
        1905,
        "Ann. Phys.",
        "17",
        "891",
    ),
    Untitled(
        "aps",
        "B. P. Abbott et al. (LIGO Scientific Collaboration and Virgo Collaboration), Phys. Rev. "
        "Lett. 116, 061102 (2016).",
        "Abbott",
        2016,
        "Phys. Rev. Lett.",
        "116",
        "061102",
        truncated=True,
    ),
    Untitled(
        "aps",
        "J. Bardeen, L. N. Cooper, and J. R. Schrieffer, Phys. Rev. 108, 1175 (1957).",
        "Bardeen",
        1957,
        "Phys. Rev.",
        "108",
        "1175",
    ),
    Untitled(
        "aps",
        "P. Hohenberg and W. Kohn, Phys. Rev. 136, B864 (1964).",
        "Hohenberg",
        1964,
        "Phys. Rev.",
        "136",
        "B864",
    ),
    Untitled(
        "aps",
        "M. Born and R. Oppenheimer, Ann. Phys. (Leipzig) 389, 457 (1927).",
        "Born",
        1927,
        "Ann. Phys. (Leipzig)",
        "389",
        "457",
    ),
    Untitled(
        "aps",
        "G. 't Hooft, Nucl. Phys. B 72, 461 (1974).",
        "'t Hooft",
        1974,
        "Nucl. Phys. B",
        "72",
        "461",
    ),
    Untitled(
        "aps",
        "Planck Collaboration, Astron. Astrophys. 641, A6 (2020).",
        "Planck Collaboration",
        2020,
        "Astron. Astrophys.",
        "641",
        "A6",
    ),
    Untitled(
        "aps",
        "J. M. Maldacena, Adv. Theor. Math. Phys. 2, 231 (1998) [arXiv:hep-th/9711200].",
        "Maldacena",
        1998,
        "Adv. Theor. Math. Phys.",
        "2",
        "231",
    ),
    Untitled(
        "aps",
        "R. Car and M. Parrinello, Phys. Rev. Lett. 55, 2471 (1985).",
        "Car",
        1985,
        "Phys. Rev. Lett.",
        "55",
        "2471",
    ),
    Untitled(
        "aip",
        "A. D. Becke, J. Chem. Phys. 98, 5648 (1993).",
        "Becke",
        1993,
        "J. Chem. Phys.",
        "98",
        "5648",
    ),
    Untitled(
        "aip",
        "S. Grimme, J. Antony, S. Ehrlich, and H. Krieg, J. Chem. Phys. 132, 154104 (2010).",
        "Grimme",
        2010,
        "J. Chem. Phys.",
        "132",
        "154104",
    ),
    Untitled(
        "aip",
        "H. J. Monkhorst and J. D. Pack, Phys. Rev. B 13, 5188 (1976).",
        "Monkhorst",
        1976,
        "Phys. Rev. B",
        "13",
        "5188",
    ),
    Untitled(
        "aip",
        "C. Adamo and V. Barone, J. Chem. Phys. 110, 6158 (1999).",
        "Adamo",
        1999,
        "J. Chem. Phys.",
        "110",
        "6158",
    ),
    Untitled(
        "acs",
        "Smith, J. A.; Jones, B. C. J. Am. Chem. Soc. 2010, 132, 1234–1240.",
        "Smith",
        2010,
        "J. Am. Chem. Soc.",
        "132",
        "1234",
    ),
    Untitled(
        "acs",
        "Kohn, W.; Sham, L. J. Phys. Rev. 1965, 140, A1133.",
        "Kohn",
        1965,
        "Phys. Rev.",
        "140",
        "A1133",
    ),
    Untitled(
        "acs",
        "Becke, A. D. J. Chem. Phys. 1993, 98, 5648–5652.",
        "Becke",
        1993,
        "J. Chem. Phys.",
        "98",
        "5648",
    ),
    Untitled(
        "acs",
        "Lee, C.; Yang, W.; Parr, R. G. Phys. Rev. B 1988, 37, 785–789.",
        "Lee",
        1988,
        "Phys. Rev. B",
        "37",
        "785",
    ),
    Untitled(
        "acs",
        "Frisch, M. J.; Pople, J. A.; Binkley, J. S. J. Chem. Phys. 1984, 80, 3265−3269.",
        "Frisch",
        1984,
        "J. Chem. Phys.",
        "80",
        "3265",
    ),
    Untitled(
        "acs",
        "Hanwell, M. D.; Curtis, D. E.; Lonie, D. C.; Vandermeersch, T.; Zurek, E.; Hutchison, "
        "G. R. J. Cheminf. 2012, 4, 17.",
        "Hanwell",
        2012,
        "J. Cheminf.",
        "4",
        "17",
    ),
    Untitled(
        "science",
        "K. S. Novoselov et al., Science 306, 666 (2004).",
        "Novoselov",
        2004,
        "Science",
        "306",
        "666",
        truncated=True,
    ),
    Untitled(
        "science", "A. K. Geim, Science 324, 1530 (2009).", "Geim", 2009, "Science", "324", "1530"
    ),
    Untitled(
        "science",
        "J. D. Watson, F. H. C. Crick, Nature 171, 737 (1953).",
        "Watson",
        1953,
        "Nature",
        "171",
        "737",
    ),
    Untitled(
        "nature-short",
        "Novoselov, K. S. et al. Nature 438, 197–200 (2005).",
        "Novoselov",
        2005,
        "Nature",
        "438",
        "197",
        truncated=True,
    ),
    Untitled(
        "nature-short",
        "Geim, A. K. & Novoselov, K. S. Nature Mater. 6, 183–191 (2007).",
        "Geim",
        2007,
        "Nature Mater.",
        "6",
        "183",
    ),
    Untitled(
        "nature-short",
        "LeCun, Y., Bengio, Y. & Hinton, G. Nature 521, 436–444 (2015).",
        "LeCun",
        2015,
        "Nature",
        "521",
        "436",
    ),
    Untitled(
        "rsc",
        "J. A. Smith and B. C. Jones, J. Am. Chem. Soc., 2010, 132, 1234.",
        "Smith",
        2010,
        "J. Am. Chem. Soc.",
        "132",
        "1234",
    ),
    Untitled(
        "rsc",
        "S. Grimme, J. Comput. Chem., 2006, 27, 1787–1799.",
        "Grimme",
        2006,
        "J. Comput. Chem.",
        "27",
        "1787",
    ),
    Untitled(
        "rsc",
        "A. D. Becke and E. R. Johnson, J. Chem. Phys., 2005, 123, 154101.",
        "Becke",
        2005,
        "J. Chem. Phys.",
        "123",
        "154101",
    ),
    Untitled(
        "rsc",
        "K. C. Nicolaou, Angew. Chem., Int. Ed., 2013, 52, 131–146.",
        "Nicolaou",
        2013,
        "Angew. Chem., Int. Ed.",
        "52",
        "131",
    ),
    Untitled(
        "iop",
        "Giannozzi P et al 2009 J. Phys.: Condens. Matter 21 395502",
        "Giannozzi",
        2009,
        "J. Phys.: Condens. Matter",
        "21",
        "395502",
        truncated=True,
    ),
    Untitled(
        "iop",
        "Strite S and Morkoc H 1992 J. Vac. Sci. Technol. B 10 1237",
        "Strite",
        1992,
        "J. Vac. Sci. Technol. B",
        "10",
        "1237",
    ),
    Untitled(
        "iop",
        "Novoselov K S, Geim A K, Morozov S V, Jiang D, Zhang Y, Dubonos S V, Grigorieva I V and "
        "Firsov A A 2004 Science 306 666",
        "Novoselov",
        2004,
        "Science",
        "306",
        "666",
    ),
    Untitled(
        "iop",
        "Hohenberg P and Kohn W 1964 Phys. Rev. 136 B864",
        "Hohenberg",
        1964,
        "Phys. Rev.",
        "136",
        "B864",
    ),
    Untitled(
        "elsevier",
        "[1] G. Aad, et al., Phys. Lett. B 716 (2012) 1–29.",
        "Aad",
        2012,
        "Phys. Lett. B",
        "716",
        "1",
        truncated=True,
    ),
    Untitled(
        "elsevier",
        "[3] G. Kresse, J. Furthmüller, Comput. Mater. Sci. 6 (1996) 15–50.",
        "Kresse",
        1996,
        "Comput. Mater. Sci.",
        "6",
        "15",
    ),
    Untitled(
        "elsevier",
        "[4] J.P. Perdew, K. Burke, M. Ernzerhof, Phys. Rev. Lett. 77 (1996) 3865–3868.",
        "Perdew",
        1996,
        "Phys. Rev. Lett.",
        "77",
        "3865",
    ),
    Untitled(
        "elsevier",
        "[5] P.E. Blöchl, Phys. Rev. B 50 (1994) 17953–17979.",
        "Blöchl",
        1994,
        "Phys. Rev. B",
        "50",
        "17953",
    ),
)


@pytest.mark.parametrize(
    "case", UNTITLED, ids=[f"{i:02d}-{c.style}" for i, c in enumerate(UNTITLED)]
)
def test_a_reference_printed_without_a_title_gets_none_and_its_coordinates(
    case: Untitled,
) -> None:
    _assert_read_without_title(case)


def _assert_read_without_title(case: Untitled) -> None:
    parsed = parse_reference(case.raw)
    assert parsed.title is None
    assert parsed.form == "journal"
    assert parsed.confidence >= MIN_CONFIDENCE
    assert _first(parsed) == case.first
    assert parsed.authors_truncated is case.truncated
    assert parsed.year == case.year
    assert parsed.venue == case.venue
    assert parsed.volume == case.volume
    assert parsed.pages is not None
    assert first_page(parsed.pages) == case.page
    assert printed_without_title(case.raw) == parsed


def test_the_untitled_table_covers_the_styles_that_leave_titles_out() -> None:
    assert len(UNTITLED) >= 25
    assert {case.style for case in UNTITLED} == {
        "aps",
        "aip",
        "acs",
        "science",
        "nature-short",
        "rsc",
        "iop",
        "elsevier",
    }


def test_no_titled_reference_in_the_table_is_read_without_its_title() -> None:
    for case in CASES:
        if case.title is not None:
            assert printed_without_title(case.raw) is None, case.raw


@pytest.mark.parametrize(
    ("raw", "first", "given"),
    [
        # The "J." before the journal is Sham's last initial: "J. Phys. Rev." is no journal.
        ("Kohn, W.; Sham, L. J. Phys. Rev. 1965, 140, A1133.", "Sham", "L. J."),
        # Here it starts the journal: "Am. Chem. Soc." is no journal.
        ("Smith, J. A.; Jones, B. C. J. Am. Chem. Soc. 2010, 132, 1234.", "Jones", "B. C."),
        # "J. Am" after a comma is not another author.
        ("J. A. Smith and B. C. Jones, J. Am. Chem. Soc., 2010, 132, 1234.", "Jones", "B. C."),
        ("A. D. Becke, J. Chem. Phys. 98, 5648 (1993).", "Becke", "A. D."),
    ],
)
def test_the_journal_takes_back_the_words_an_author_list_would_swallow(
    raw: str, first: str, given: str
) -> None:
    parsed = parse_reference(raw)
    assert parsed.authors[-1] == Author(family=first, given=given)


@pytest.mark.parametrize(
    ("raw", "title"),
    [
        (
            "Novoselov, K. S.; Geim, A. K. Electric Field Effect in Atomically Thin Carbon Films. "
            "Science 2004, 306, 666–669.",
            "Electric Field Effect in Atomically Thin Carbon Films",
        ),
        (
            "Perdew, J. P.; Burke, K.; Ernzerhof, M. Generalized Gradient Approximation Made Easy. "
            "Phys. Rev. Lett. 1996, 77, 3865.",
            "Generalized Gradient Approximation Made Easy",
        ),
        (
            "S. Weinberg, A Model of Leptons, Phys. Rev. Lett. 19, 1264 (1967).",
            "A Model of Leptons",
        ),
        (
            "Geim, A. K. & Novoselov, K. S. The rise of graphene. Nature Mater. 6, 183–191 (2007).",
            "The rise of graphene",
        ),
        (
            "Kohn, W.; Sham, L. J. Self-Consistent Equations Including Exchange and Correlation "
            "Effects. Phys. Rev. 1965, 140, A1133.",
            "Self-Consistent Equations Including Exchange and Correlation Effects",
        ),
        (
            "[1] G. Aad, et al., Observation of a new particle in the search for the Standard "
            "Model Higgs boson, Phys. Lett. B 716 (2012) 1–29.",
            "Observation of a new particle in the search for the Standard Model Higgs boson",
        ),
        (
            "Smith, J. A.; Jones, B. C. Quantum Dots. J. Am. Chem. Soc. 2010, 132, 1234–1240.",
            "Quantum Dots",
        ),
        (
            "J. A. Smith and B. C. Jones, Quantum dots in cavities, J. Am. Chem. Soc., 2010, 132, "
            "1234.",
            "Quantum dots in cavities",
        ),
    ],
)
def test_a_title_before_journal_coordinates_is_kept(raw: str, title: str) -> None:
    parsed = parse_reference(raw)
    assert parsed.title == title
    assert printed_without_title(raw) is None


@pytest.mark.parametrize(
    "raw",
    [
        # Two articles in one entry: the reading without a title does not apply, and the journal
        # name with its volume must not become the title instead.
        "A. Einstein, Ann. Phys. 17, 891 (1905); 18, 639 (1905).",
        "B. P. Abbott et al. (LIGO Scientific Collaboration and Virgo Collaboration), Phys. Rev. "
        "Lett. 116, 061102 (2016); 116, 241103 (2016).",
        "Kohn, W.; Sham, L. J. Phys. Rev. 1965, 140, A1133; Phys. Rev. 1966, 145, 561.",
        "A. D. Becke, J. Chem. Phys. 98, 5648 (1993); ibid. 98, 1372 (1993).",
        "Hanwell, M. D.; Hutchison, G. R. J. Cheminf. 2012, 4, 17; J. Cheminf. 2013, 5, 1.",
        "Y. LeCun, Y. Bengio, and G. Hinton, Nature 521, 436 (2015), see also the review.",
    ],
)
def test_a_journal_name_is_never_taken_for_a_title(raw: str) -> None:
    assert parse_reference(raw).title is None


@pytest.mark.parametrize(
    "tail",
    ["[x] " * 400, "https://a.b/c " * 120, "doi:10.1/x " * 150, "accessed 2020 " * 120],
)
def test_text_after_the_numbers_is_rejected_in_linear_time(tail: str) -> None:
    raw = f"A. Smith, Phys. Rev. 1, 2 (2000) {tail}!"
    started = time.perf_counter()
    parse_reference(raw)
    assert time.perf_counter() - started < 1


def test_identifiers_survive_a_parse_without_confidence() -> None:
    parsed = parse_reference(
        "Deep Learning. Nature 521, 436–444 (2015). https://doi.org/10.1038/nature14539"
    )
    assert parsed.title is None
    assert parsed.authors == ()
    assert parsed.year is None
    assert parsed.venue is None
    assert parsed.confidence < MIN_CONFIDENCE
    assert parsed.doi == "10.1038/nature14539"
    assert parsed.url is None


def test_arxiv_identifier_and_preprint_server() -> None:
    parsed = parse_reference(
        "Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training of "
        "deep bidirectional transformers for language understanding. arXiv preprint "
        "arXiv:1810.04805, 2018."
    )
    assert parsed.arxiv_id == "1810.04805"
    assert parsed.venue == "arXiv"
    assert parsed.year == 2018
    assert [author.family for author in parsed.authors] == ["Devlin", "Chang", "Lee", "Toutanova"]


def test_an_isbn_needs_its_label() -> None:
    labelled = parse_reference(
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press. "
        "ISBN 978-0-262-03561-3."
    )
    unlabelled = parse_reference(
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press, "
        "item 0262035618."
    )
    assert labelled.isbn == "9780262035613"
    assert unlabelled.isbn is None


def test_the_url_is_the_first_link_that_is_not_a_doi_link() -> None:
    parsed = parse_reference(
        "Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. "
        "https://doi.org/10.48550/arXiv.2006.11239. https://arxiv.org/abs/2006.11239)."
    )
    assert parsed.url == "https://arxiv.org/abs/2006.11239"
    assert parsed.doi == "10.48550/arxiv.2006.11239"
    assert parsed.arxiv_id == "2006.11239"


@pytest.mark.parametrize(
    ("raw", "truncated", "count"),
    [
        (
            "Jumper, J. et al. Highly accurate protein structure prediction with AlphaFold. "
            "Nature 596, 583–589 (2021).",
            True,
            1,
        ),
        (
            "Gulshan V, Peng L, Coram M, et al. Development and validation of a deep learning "
            "algorithm for detection of diabetic retinopathy in retinal fundus photographs. "
            "JAMA. 2016;316(22):2402-2410.",
            True,
            3,
        ),
        (
            "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521(7553), "
            "436–444.",
            False,
            3,
        ),
    ],
)
def test_et_al_marks_the_author_list_as_truncated(raw: str, truncated: bool, count: int) -> None:
    parsed = parse_reference(raw)
    assert parsed.authors_truncated is truncated
    assert len(parsed.authors) == count


@pytest.mark.parametrize(
    ("raw", "first"),
    [
        (
            "Laurens van der Maaten and Geoffrey Hinton. Visualizing data using t-SNE. Journal "
            "of Machine Learning Research, 9(Nov):2579–2605, 2008.",
            Author(family="van der Maaten", given="Laurens"),
        ),
        (
            "Polack FP, Thomas SJ, Kitchin N. Safety and efficacy of the BNT162b2 mRNA Covid-19 "
            "vaccine. N Engl J Med. 2020;383(27):2603-15.",
            Author(family="Polack", given="FP"),
        ),
        (
            "Gomez, A. N., & Kaiser, Ł. (2017). One model to learn them all. arXiv. "
            "https://arxiv.org/abs/1706.05137",
            Author(family="Gomez", given="A. N."),
        ),
        (
            "[4] J.-P. Serre, “Faisceaux algébriques cohérents,” Ann. of Math., vol. 61, no. 2, "
            "pp. 197–278, 1955.",
            Author(family="Serre", given="J.-P."),
        ),
        (
            "Kuhn, Thomas S. 1962. The Structure of Scientific Revolutions. Chicago: University "
            "of Chicago Press.",
            Author(family="Kuhn", given="Thomas S."),
        ),
        (
            "World Health Organization. Global tuberculosis report 2023. Geneva: World Health "
            "Organization; 2023.",
            Author(family="World Health Organization"),
        ),
    ],
)
def test_names_keep_given_names_particles_and_organisations(raw: str, first: Author) -> None:
    assert parse_reference(raw).authors[0] == first


@pytest.mark.parametrize(
    ("raw", "venue"),
    [
        (
            "[1] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image "
            "recognition,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Jun. 2016, "
            "pp. 770–778.",
            "Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)",
        ),
        (
            "K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. "
            "In CVPR, pages 770–778, 2016.",
            "CVPR",
        ),
        (
            "[2] S. Ren, K. He, R. Girshick, and J. Sun, “Faster R-CNN: Towards real-time object "
            "detection with region proposal networks,” IEEE Trans. Pattern Anal. Mach. Intell., "
            "vol. 39, no. 6, pp. 1137–1149, Jun. 2017.",
            "IEEE Trans. Pattern Anal. Mach. Intell.",
        ),
        (
            "Polack FP, Thomas SJ, Kitchin N, et al. Safety and efficacy of the BNT162b2 mRNA "
            "Covid-19 vaccine. N Engl J Med. 2020;383(27):2603-15.",
            "N Engl J Med",
        ),
        (
            "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521(7553), "
            "436–444.",
            "Nature",
        ),
        (
            "Ashish Vaswani, Noam Shazeer, and Niki Parmar. 2017. Attention is All you Need. In "
            "Advances in Neural Information Processing Systems 30. Curran Associates, Inc., "
            "5998–6008.",
            "Advances in Neural Information Processing Systems 30",
        ),
        (
            "Granovetter, Mark S. 1973. “The Strength of Weak Ties.” American Journal of "
            "Sociology 78 (6): 1360–80.",
            "American Journal of Sociology",
        ),
        (
            "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning internal "
            "representations by error propagation. In D. E. Rumelhart & J. L. McClelland (Eds.), "
            "Parallel distributed processing (Vol. 1, pp. 318–362). MIT Press.",
            "Parallel distributed processing",
        ),
        (
            "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.",
            None,
        ),
    ],
)
def test_venues(raw: str, venue: str | None) -> None:
    assert parse_reference(raw).venue == venue


@pytest.mark.parametrize("marker", ["[12] ", "12. ", "(12) ", "12) ", "[GBC16] ", "  ", ""])
def test_list_markers_are_skipped(marker: str) -> None:
    parsed = parse_reference(
        f"{marker}K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image "
        "recognition. In CVPR, pages 770–778, 2016."
    )
    assert parsed.title == "Deep residual learning for image recognition"
    assert _first(parsed) == "He"


def test_a_title_broken_across_lines_is_returned_as_printed() -> None:
    raw = (
        "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term\nmemory. Neural "
        "Computation, 9(8), 1735–1780."
    )
    parsed = parse_reference(raw)
    assert parsed.title == "Long short-term\nmemory"
    assert parsed.title in raw


def test_a_question_mark_ending_the_title_is_kept() -> None:
    parsed = parse_reference(
        "Stigler, S. M. (1983). Who discovered Bayes's theorem? The American Statistician, "
        "37(4a), 290–296."
    )
    assert parsed.title == "Who discovered Bayes's theorem?"
    assert parsed.venue == "The American Statistician"


def test_reference_fields_build_a_reference() -> None:
    raw = (
        "Jumper, J. et al. Highly accurate protein structure prediction with AlphaFold. Nature "
        "596, 583–589 (2021). https://doi.org/10.1038/s41586-021-03819-2"
    )
    parsed = parse_reference(raw)
    reference = Reference(id="ref-1", index=0, raw=raw, **parsed.reference_fields())
    assert reference.title == "Highly accurate protein structure prediction with AlphaFold"
    assert reference.authors == [Author(family="Jumper", given="J.")]
    assert reference.authors_truncated
    assert reference.year == 2021
    assert reference.venue == "Nature"
    assert reference.doi == "10.1038/s41586-021-03819-2"


_PIECES = st.sampled_from(
    [
        "Smith, J. A.,",
        "& Jones, K.",
        "K. He,",
        "and J. Sun",
        "Wang D,",
        "et al.",
        "(2020).",
        "2019.",
        "“Deep learning,”",
        '"A title,"',
        "In Proc. IEEE Conf.",
        "Nature 521, 436–444 (2015).",
        "N Engl J Med. 2020;383(27):2603-15.",
        "arXiv:1706.03762",
        "https://doi.org/10.1038/nature14539",
        "pp. 1–9.",
        "Title: Subtitle.",
        "vs.",
        "U.S.",
        "?",
        ":",
        ",",
        ".",
        "  ",
        "\n",
        "Ł",
        "‘",
        "’",
    ]
)


@settings(max_examples=300, deadline=None)
@given(st.lists(_PIECES, max_size=25).map(" ".join) | st.text(max_size=300))
def test_any_string_parses_and_a_title_is_always_a_substring(raw: str) -> None:
    parsed = parse_reference(raw)
    assert 0.0 <= parsed.confidence <= 1.0
    if parsed.title is not None:
        assert parsed.title in raw
        assert parsed.confidence >= MIN_CONFIDENCE


@pytest.mark.parametrize(
    ("name", "author"),
    [
        ("van der Maaten, L.", Author(family="van der Maaten", given="L.")),
        ("Silver D", Author(family="Silver", given="D")),
        ("Shi ZL", Author(family="Shi", given="ZL")),
        ("Brox T.", Author(family="Brox", given="T.")),
        ("Ashish Vaswani", Author(family="Vaswani", given="Ashish")),
        ("Quoc V. Le", Author(family="Le", given="Quoc V.")),
        ("Vaswani, et al.", Author(family="Vaswani")),
        ("Vaswani et al.", Author(family="Vaswani")),
        ("World Health Organization", Author(family="World Health Organization")),
        ("IPCC", Author(family="IPCC")),
        ("et al.", None),
        ("  ", None),
    ],
)
def test_author_from_name(name: str, author: Author | None) -> None:
    assert author_from_name(name) == author


# --- author lists that print names unusually --------------------------------------------------


@dataclass(frozen=True, slots=True)
class Listed:
    style: str
    raw: str
    families: tuple[str, ...]
    """Family names of every author, in order."""
    title: str
    year: int
    truncated: bool = False


AUTHOR_LISTS: tuple[Listed, ...] = (
    Listed(
        "hyphenated-given",
        "Scott Wen-tau Yih, Ming-Wei Chang, Xiaodong He, and Jianfeng Gao. Semantic parsing via "
        "staged query graph generation: Question answering with knowledge base. In Proceedings "
        "of the 53rd Annual Meeting of the Association for Computational Linguistics, pages "
        "1321–1331, 2015.",
        ("Yih", "Chang", "He", "Gao"),
        "Semantic parsing via staged query graph generation: Question answering with knowledge "
        "base",
        2015,
    ),
    Listed(
        "hyphenated-given",
        "Eunsol Choi, He He, Mohit Iyyer, Mark Yatskar, Wen-tau Yih, Yejin Choi, Percy Liang, and "
        "Luke Zettlemoyer. Quac: Question answering in context. arXiv preprint arXiv:1808.07036, "
        "2018.",
        ("Choi", "He", "Iyyer", "Yatskar", "Yih", "Choi", "Liang", "Zettlemoyer"),
        "Quac: Question answering in context",
        2018,
    ),
    Listed(
        "hyphenated-given",
        "Hsuan-tien Lin, Chih-jen Lin, and Ruby C Weng. A note on Platt's probabilistic outputs "
        "for support vector machines. Machine Learning, 68(3):267–276, 2007.",
        ("Lin", "Lin", "Weng"),
        "A note on Platt's probabilistic outputs for support vector machines",
        2007,
    ),
    Listed(
        "bare-initials",
        "Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. Triviaqa: A large scale "
        "distantly supervised challenge dataset for reading comprehension. arXiv preprint "
        "arXiv:1705.03551, 2017.",
        ("Joshi", "Choi", "Weld", "Zettlemoyer"),
        "Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension",
        2017,
    ),
    Listed(
        "bare-initials",
        "Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document "
        "transformer. arXiv preprint arXiv:2004.05150, 2020.",
        ("Beltagy", "Peters", "Cohan"),
        "Longformer: The long-document transformer",
        2020,
    ),
    Listed(
        "bare-initials",
        "Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H Chi, "
        "Quoc V Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large "
        "language models. In Advances in Neural Information Processing Systems, volume 35, pages "
        "24824–24837, 2022.",
        ("Wei", "Wang", "Schuurmans", "Bosma", "Ichter", "Xia", "Chi", "Le", "Zhou"),
        "Chain-of-thought prompting elicits reasoning in large language models",
        2022,
    ),
    Listed(
        "bare-initials",
        "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, "
        "Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural "
        "information processing systems, 30, 2017.",
        ("Vaswani", "Shazeer", "Parmar", "Uszkoreit", "Jones", "Gomez", "Kaiser", "Polosukhin"),
        "Attention is all you need",
        2017,
    ),
    Listed(
        "particles",
        "Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An "
        "adversarial winograd schema challenge at scale. Communications of the ACM, "
        "64(9):99–106, 2021.",
        ("Sakaguchi", "Le Bras", "Bhagavatula", "Choi"),
        "Winogrande: An adversarial winograd schema challenge at scale",
        2021,
    ),
    Listed(
        "particles",
        "Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, "
        "Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. "
        "Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374, "
        "2021.",
        (
            "Chen",
            "Tworek",
            "Jun",
            "Yuan",
            "de Oliveira Pinto",
            "Kaplan",
            "Edwards",
            "Burda",
            "Joseph",
            "Brockman",
        ),
        "Evaluating large language models trained on code",
        2021,
        truncated=True,
    ),
    Listed(
        "particles",
        "Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh "
        "Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile "
        "Saulnier, et al. Mistral 7B. arXiv preprint arXiv:2310.06825, 2023.",
        (
            "Jiang",
            "Sablayrolles",
            "Mensch",
            "Bamford",
            "Chaplot",
            "de las Casas",
            "Bressand",
            "Lengyel",
            "Lample",
            "Saulnier",
        ),
        "Mistral 7B",
        2023,
        truncated=True,
    ),
    Listed(
        "accents",
        "Karén Simonyan and Andrew Zisserman. Very deep convolutional networks for large-scale "
        "image recognition. In International Conference on Learning Representations, 2015.",
        ("Simonyan", "Zisserman"),
        "Very deep convolutional networks for large-scale image recognition",
        2015,
    ),
    Listed(
        "accents",
        "Denny Zhou, Nathanael Schärli, Le Hou, Jason Wei, Nathan Scales, Xuezhi Wang, Dale "
        "Schuurmans, Claire Cui, Olivier Bousquet, Quoc V Le, and Ed H Chi. Least-to-most "
        "prompting enables complex reasoning in large language models. In The Eleventh "
        "International Conference on Learning Representations, 2023.",
        (
            "Zhou",
            "Schärli",
            "Hou",
            "Wei",
            "Scales",
            "Wang",
            "Schuurmans",
            "Cui",
            "Bousquet",
            "Le",
            "Chi",
        ),
        "Least-to-most prompting enables complex reasoning in large language models",
        2023,
    ),
    Listed(
        "empty-slot",
        "Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won "
        "Chung, Aakanksha Chowdhery, Quoc V Le, Ed H Chi, Denny Zhou, , and Jason Wei. "
        "Challenging big-bench tasks and whether chain-of-thought can solve them. arXiv preprint "
        "arXiv:2210.09261, 2022.",
        (
            "Suzgun",
            "Scales",
            "Schärli",
            "Gehrmann",
            "Tay",
            "Chung",
            "Chowdhery",
            "Le",
            "Chi",
            "Zhou",
            "Wei",
        ),
        "Challenging big-bench tasks and whether chain-of-thought can solve them",
        2022,
    ),
    Listed(
        "long-list",
        "Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, "
        "Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, "
        "Thomas Hennigan, Eric Noland, Katherine Millican, George van den Driessche, Bogdan "
        "Damoc, Aurelia Guy, Simon Osindero, Karén Simonyan, Erich Elsen, Oriol Vinyals, Jack "
        "Rae, and Laurent Sifre. An empirical analysis of compute-optimal large language model "
        "training. In Advances in Neural Information Processing Systems, volume 35, 2022.",
        (
            "Hoffmann",
            "Borgeaud",
            "Mensch",
            "Buchatskaya",
            "Cai",
            "Rutherford",
            "de Las Casas",
            "Hendricks",
            "Welbl",
            "Clark",
            "Hennigan",
            "Noland",
            "Millican",
            "van den Driessche",
            "Damoc",
            "Guy",
            "Osindero",
            "Simonyan",
            "Elsen",
            "Vinyals",
            "Rae",
            "Sifre",
        ),
        "An empirical analysis of compute-optimal large language model training",
        2022,
    ),
    Listed(
        "long-list",
        "Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla "
        "Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini "
        "Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, "
        "Daniel Ziegler, Jeffrey Wu, Clemens Winter, Chris Hesse, Mark Chen, Eric Sigler, Mateusz "
        "Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec "
        "Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. In "
        "Advances in Neural Information Processing Systems, volume 33, pages 1877–1901, 2020.",
        (
            "Brown",
            "Mann",
            "Ryder",
            "Subbiah",
            "Kaplan",
            "Dhariwal",
            "Neelakantan",
            "Shyam",
            "Sastry",
            "Askell",
            "Agarwal",
            "Herbert-Voss",
            "Krueger",
            "Henighan",
            "Child",
            "Ramesh",
            "Ziegler",
            "Wu",
            "Winter",
            "Hesse",
            "Chen",
            "Sigler",
            "Litwin",
            "Gray",
            "Chess",
            "Clark",
            "Berner",
            "McCandlish",
            "Radford",
            "Sutskever",
            "Amodei",
        ),
        "Language models are few-shot learners",
        2020,
    ),
)


@pytest.mark.parametrize(
    "case", AUTHOR_LISTS, ids=[f"{i:02d}-{c.style}" for i, c in enumerate(AUTHOR_LISTS)]
)
def test_the_whole_author_list_is_read_and_the_title_is_the_sentence_after_it(
    case: Listed,
) -> None:
    parsed = parse_reference(case.raw)
    assert tuple(author.family for author in parsed.authors) == case.families
    assert parsed.authors_truncated is case.truncated
    assert parsed.title == case.title
    assert parsed.year == case.year
    assert parsed.form == "titled"


def test_the_author_list_table_covers_each_kind_of_unusual_name() -> None:
    assert {case.style for case in AUTHOR_LISTS} == {
        "hyphenated-given",
        "bare-initials",
        "particles",
        "accents",
        "empty-slot",
        "long-list",
    }
    assert max(len(case.families) for case in AUTHOR_LISTS) >= 30
    for case in AUTHOR_LISTS:
        assert case.title in case.raw


@pytest.mark.parametrize(
    ("name", "author"),
    [
        ("Wen-tau Yih", Author(family="Yih", given="Wen-tau")),
        ("Daniel S Weld", Author(family="Weld", given="Daniel S")),
        ("Diego de Las Casas", Author(family="de Las Casas", given="Diego")),
        ("George van den Driessche", Author(family="van den Driessche", given="George")),
        ("Ronan Le Bras", Author(family="Le Bras", given="Ronan")),
        (
            "Henrique Ponde de Oliveira Pinto",
            Author(family="de Oliveira Pinto", given="Henrique Ponde"),
        ),
        ("Quoc V Le", Author(family="Le", given="Quoc V")),
        ("Martin Luther King Jr.", Author(family="King", given="Martin Luther")),
    ],
)
def test_full_names_keep_particles_with_the_family_name(name: str, author: Author) -> None:
    assert author_from_name(name) == author


# --- where a title ends -------------------------------------------------------------------------

_VENUE_OR_LOCATOR_RE = re.compile(
    r"ar[xX]iv\s+preprint|ar[xX]iv:\s*\d|(?:^|[.,]\s)In\s+(?:Advances|Proceedings)\b"
    r"|,\s+pages\s+\d|,\s+volume\s+\d|\bURL\b|https?://"
)


@pytest.mark.parametrize(
    ("raw", "title", "venue"),
    [
        pytest.param(
            "Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating long sequences "
            "with sparse transformers. arXiv preprint arXiv:1904.10509, 2019.",
            "Generating long sequences with sparse transformers",
            "arXiv",
            id="arxiv-preprint",
        ),
        pytest.param(
            "Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. "
            "FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In "
            "Advances in Neural Information Processing Systems, 2022.",
            "FlashAttention: Fast and memory-efficient exact attention with IO-awareness",
            "Advances in Neural Information Processing Systems",
            id="in-advances",
        ),
        pytest.param(
            "Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, "
            "Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large "
            "language model serving with pagedattention. In Proceedings of the ACM SIGOPS 29th "
            "Symposium on Operating Systems Principles, 2023.",
            "Efficient memory management for large language model serving with pagedattention",
            "Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles",
            id="in-proceedings",
        ),
        pytest.param(
            "Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini "
            "Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, "
            "and Ilya Sutskever. Learning transferable visual models from natural language "
            "supervision. In International Conference on Machine Learning, pages 8748–8763. PMLR, "
            "2021.",
            "Learning transferable visual models from natural language supervision",
            "International Conference on Machine Learning",
            id="in-venue-pages",
        ),
        pytest.param(
            "Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, "
            "Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In "
            "International Conference on Learning Representations, volume 1, page 3, 2022.",
            "LoRA: Low-rank adaptation of large language models",
            "International Conference on Learning Representations",
            id="in-venue-volume",
        ),
        pytest.param(
            "Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization. "
            "International Conference on Learning Representations, volume 3, 2015.",
            "Adam: A method for stochastic optimization",
            "International Conference on Learning Representations",
            id="venue-volume",
        ),
        pytest.param(
            "Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael "
            "Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer "
            "learning with a unified text-to-text transformer. Journal of Machine Learning "
            "Research, 21(140):1–67, 2020. URL http://jmlr.org/papers/v21/20-074.html.",
            "Exploring the limits of transfer learning with a unified text-to-text transformer",
            "Journal of Machine Learning Research",
            id="url",
        ),
        pytest.param(
            "Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. "
            "Language models are unsupervised multitask learners. OpenAI blog, 1(8):9, 2019. URL "
            "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_"
            "multitask_learners.pdf.",
            "Language models are unsupervised multitask learners",
            "OpenAI blog",
            id="sentence-case-journal-and-url",
        ),
        pytest.param(
            "Leo Gao, Jonathan Tow, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, "
            "Laurence Golding, Jeffrey Hsu, Kyle McDonell, Niklas Muennighoff, Jason Phang, Laria "
            "Reynolds, Eric Tang, Anish Thite, Ben Wang, Kevin Wang, and Andy Zou. A framework for "
            "few-shot language model evaluation, September 2021. URL "
            "https://doi.org/10.5281/zenodo.5371628.",
            "A framework for few-shot language model evaluation",
            None,
            id="date-and-url",
        ),
        pytest.param(
            "R. Weiss, Electromagnetically coupled broadband gravitational antenna, Quarterly "
            "Report of the Research Laboratory for Electronics, MIT Report No. 105, 1972, "
            "https://dcc.ligo.org/LIGO-P720002/public/main.",
            "Electromagnetically coupled broadband gravitational antenna",
            None,
            id="report-series",
        ),
        pytest.param(
            "Tinkham, M. Introduction to superconductivity (Courier Corporation, 1996).",
            "Introduction to superconductivity",
            None,
            id="publisher-note",
        ),
        pytest.param(
            "I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning. MIT Press.",
            "Deep Learning",
            None,
            id="ieee-book",
        ),
    ],
)
def test_the_title_ends_before_the_venue_and_the_locators(
    raw: str, title: str, venue: str | None
) -> None:
    parsed = parse_reference(raw)
    assert parsed.title == title
    assert parsed.venue == venue


def test_no_title_ever_carries_a_venue_or_a_locator() -> None:
    raws = [case.raw for case in (*CASES, *AUTHOR_LISTS)]
    for raw in raws:
        title = parse_reference(raw).title
        assert title is None or not _VENUE_OR_LOCATOR_RE.search(title), raw


def test_the_year_of_a_book_comes_from_its_publisher_note() -> None:
    parsed = parse_reference("Mott, N. F. Metal-Insulator Transitions (Taylor and Francis, 1990).")
    assert parsed.title == "Metal-Insulator Transitions"
    assert parsed.year == 1990


# --- more references printed without a title ----------------------------------------------------

UNTITLED_MORE: tuple[Untitled, ...] = (
    Untitled(
        "abbreviated-name",
        "A. Einstein, Sitzungsber. K. Preuss. Akad. Wiss. 1, 688 (1916).",
        "Einstein",
        1916,
        "Sitzungsber. K. Preuss. Akad. Wiss.",
        "1",
        "688",
    ),
    Untitled(
        "abbreviated-name",
        "K. Schwarzschild, Sitzungsber. K. Preuss. Akad. Wiss. 1, 189 (1916).",
        "Schwarzschild",
        1916,
        "Sitzungsber. K. Preuss. Akad. Wiss.",
        "1",
        "189",
    ),
    Untitled(
        "abbreviated-name",
        "P. R. Saulson, Gen. Relativ. Gravit. 43, 3289 (2011).",
        "Saulson",
        2011,
        "Gen. Relativ. Gravit.",
        "43",
        "3289",
    ),
    Untitled(
        "abbreviated-name",
        "A. Krolak and B. F. Schutz, Gen. Relativ. Gravit. 19, 1163 (1987).",
        "Krolak",
        1987,
        "Gen. Relativ. Gravit.",
        "19",
        "1163",
    ),
    Untitled(
        "abbreviated-name",
        "M. E. Gertsenshtein and V. I. Pustovoit, Sov. Phys. JETP 16, 433 (1962).",
        "Gertsenshtein",
        1962,
        "Sov. Phys. JETP",
        "16",
        "433",
    ),
    Untitled(
        "abbreviated-name",
        "V. L. Ginzburg and L. D. Landau, Zh. Eksp. Teor. Fiz. 20, 1064 (1950).",
        "Ginzburg",
        1950,
        "Zh. Eksp. Teor. Fiz.",
        "20",
        "1064",
    ),
    Untitled(
        "abbreviated-name",
        "J. Aasi et al., Class. Quantum Grav. 32, 074001 (2015).",
        "Aasi",
        2015,
        "Class. Quantum Grav.",
        "32",
        "074001",
        truncated=True,
    ),
    Untitled(
        "page-footer",
        "B. J. Meers, Phys. Rev. D 38, 2317 (1988). 061102-9",
        "Meers",
        1988,
        "Phys. Rev. D",
        "38",
        "2317",
    ),
    Untitled(
        "page-footer",
        "C. Cutler and E. E. Flanagan, Phys. Rev. D 49, 2658 (1994). 122003-15",
        "Cutler",
        1994,
        "Phys. Rev. D",
        "49",
        "2658",
    ),
    Untitled(
        "et-al",
        "J. Aasi et al. (LIGO Scientific Collaboration), Classical Quantum Gravity 32, 074001 "
        "(2015).",
        "Aasi",
        2015,
        "Classical Quantum Gravity",
        "32",
        "074001",
        truncated=True,
    ),
    Untitled(
        "et-al",
        "B. P. Abbott et al., Living Rev. Relativity 19, 1 (2016).",
        "Abbott",
        2016,
        "Living Rev. Relativity",
        "19",
        "1",
        truncated=True,
    ),
    Untitled(
        "long-family-names",
        "S. F. Portegies Zwart and S. L. W. McMillan, Astrophys. J. Lett. 528, L17 (2000).",
        "Portegies Zwart",
        2000,
        "Astrophys. J. Lett.",
        "528",
        "L17",
    ),
    Untitled(
        "long-family-names",
        "W. Del Pozzo, Phys. Rev. D 86, 043011 (2012).",
        "Del Pozzo",
        2012,
        "Phys. Rev. D",
        "86",
        "043011",
    ),
)


@pytest.mark.parametrize(
    "case", UNTITLED_MORE, ids=[f"{i:02d}-{c.style}" for i, c in enumerate(UNTITLED_MORE)]
)
def test_abbreviated_journals_page_footers_and_long_names_leave_no_title(
    case: Untitled,
) -> None:
    _assert_read_without_title(case)


@pytest.mark.parametrize(
    ("raw", "families"),
    [
        (
            "T. G. F. Li, W. Del Pozzo, S. Vitale, C. Van Den Broeck, M. Agathos, J. Veitch, "
            "K. Grover, T. Sidery, R. Sturani, and A. Vecchio, Phys. Rev. D 85, 082003 (2012).",
            (
                "Li",
                "Del Pozzo",
                "Vitale",
                "Van Den Broeck",
                "Agathos",
                "Veitch",
                "Grover",
                "Sidery",
                "Sturani",
                "Vecchio",
            ),
        ),
        (
            "S. Khan, S. Husa, M. Hannam, F. Ohme, M. Pürrer, X. Jiménez Forteza, and A. Bohé, "
            "Phys. Rev. D 93, 044007 (2016).",
            ("Khan", "Husa", "Hannam", "Ohme", "Pürrer", "Jiménez Forteza", "Bohé"),
        ),
        (
            "J. M. B. Lopes dos Santos, N. M. R. Peres, and A. H. Castro Neto, Phys. Rev. Lett. "
            "99, 256802 (2007).",
            ("Lopes dos Santos", "Peres", "Castro Neto"),
        ),
        (
            "Op de Beeck HP, Baker CI (2010) Informativeness and learning: Response to Gauthier "
            "and colleagues. Trends in Cognitive Sciences 14: 236–237.",
            ("Op de Beeck", "Baker"),
        ),
        (
            "v. Lohneysen, H., Rosch, A., Vojta, M. & Wolfle, P. Fermi-liquid instabilities at "
            "magnetic quantum phase transitions. Rev. Mod. Phys. 79, 1015 (2007).",
            ("v. Lohneysen", "Rosch", "Vojta", "Wolfle"),
        ),
        (
            "McCollam, A., Hilgenkamp, H., Zeitler, U & Maan, J. C. Quantum oscillations of the "
            "two-dimensional electron gas at the LaAlO3/SrTiO3 interface. APL Mater. 2, 022102 "
            "(2014).",
            ("McCollam", "Hilgenkamp", "Zeitler", "Maan"),
        ),
    ],
)
def test_family_names_of_several_words_and_initials_without_stops(
    raw: str, families: tuple[str, ...]
) -> None:
    assert tuple(author.family for author in parse_reference(raw).authors) == families


# --- authors and an identifier, and nothing else ----------------------------------------------


@pytest.mark.parametrize(
    ("raw", "families", "truncated", "arxiv_id"),
    [
        (
            "S. Klimenko et al., arXiv:1511.05999 [Phys. Rev. D (to be published)].",
            ("Klimenko",),
            True,
            "1511.05999",
        ),
        ("S. A. Usman et al., arXiv:1508.02357.", ("Usman",), True, "1508.02357"),
        (
            "R. Lynch, S. Vitale, R. Essick, E. Katsavounidis, and F. Robinet, arXiv:1511.05955.",
            ("Lynch", "Vitale", "Essick", "Katsavounidis", "Robinet"),
            False,
            "1511.05955",
        ),
        (
            "K. Belczynski, S. Repetto, D. Holz, R. O’Shaughnessy, T. Bulik, E. Berti, C. Fryer, "
            "M. Dominik, arXiv:1510.04615 [Astrophys. J. (to be published)].",
            (
                "Belczynski",
                "Repetto",
                "Holz",
                "O’Shaughnessy",
                "Bulik",
                "Berti",
                "Fryer",
                "Dominik",
            ),
            False,
            "1510.04615",
        ),
        (
            "B. Abbott et al., https://dcc.ligo.org/LIGO-P1500218/public/main.",
            ("Abbott",),
            True,
            None,
        ),
        ("R. Schilling (unpublished).", ("Schilling",), False, None),
        ("J. Smith and K. Jones (private communication).", ("Smith", "Jones"), False, None),
    ],
)
def test_authors_followed_only_by_an_identifier_or_a_note_have_no_title(
    raw: str, families: tuple[str, ...], truncated: bool, arxiv_id: str | None
) -> None:
    parsed = parse_reference(raw)
    assert parsed.form == "identifier"
    assert (parsed.title, parsed.venue, parsed.volume, parsed.year) == (None, None, None, None)
    assert tuple(author.family for author in parsed.authors) == families
    assert parsed.authors_truncated is truncated
    assert parsed.arxiv_id == arxiv_id
    assert printed_with_identifier_only(raw) == parsed
    assert printed_without_title(raw) is None


# --- chapters printed without a title of their own ----------------------------------------------


@dataclass(frozen=True, slots=True)
class Chapter:
    raw: str
    first: str
    book: str
    year: int
    pages: str | None
    truncated: bool = False


CHAPTERS: tuple[Chapter, ...] = (
    Chapter(
        "R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
        "(North-Holland, Amsterdam, 1983), p. 321.",
        "Drever",
        "Gravitational Radiation",
        1983,
        "321",
    ),
    Chapter(
        "R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
        "(North-Holland, Amsterdam, 1983)",
        "Drever",
        "Gravitational Radiation",
        1983,
        None,
    ),
    Chapter(
        "R. W. P. Drever et al., in Quantum Optics, Experimental Gravity, and Measurement Theory, "
        "edited by P. Meystre and M. O. Scully, NATO ASI, Ser. B, Vol. 94 (Plenum Press, New "
        "York, 1983), pp. 503–514.",
        "Drever",
        "Quantum Optics, Experimental Gravity, and Measurement Theory",
        1983,
        "503–514",
        truncated=True,
    ),
    Chapter(
        "R. W. P. Drever, The Detection of Gravitational Waves, edited by D. G. Blair (Cambridge "
        "University Press, Cambridge, England, 1991).",
        "Drever",
        "The Detection of Gravitational Waves",
        1991,
        None,
    ),
    Chapter(
        "K. S. Thorne, in 300 Years of Gravitation, edited by S. W. Hawking and W. Israel "
        "(Cambridge University Press, Cambridge, England, 1987), pp. 330–458.",
        "Thorne",
        "300 Years of Gravitation",
        1987,
        "330–458",
    ),
    Chapter(
        "S. Weinberg, in General Relativity: An Einstein Centenary Survey (Cambridge University "
        "Press, Cambridge, England, 1979), p. 790.",
        "Weinberg",
        "General Relativity: An Einstein Centenary Survey",
        1979,
        "790",
    ),
    Chapter(
        "L. Blanchet, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
        "(North-Holland, Amsterdam, 1983), Chap. 3, pp. 45–78; arXiv:gr-qc/0501030.",
        "Blanchet",
        "Gravitational Radiation",
        1983,
        "45–78",
    ),
    Chapter(
        "C. Ochsenfeld, J. Kussmann and D. S. Lambrecht, in Reviews in Computational Chemistry, "
        "John Wiley & Sons, Inc., 2007, pp. 1–82.",
        "Ochsenfeld",
        "Reviews in Computational Chemistry",
        2007,
        "1–82",
    ),
)


@pytest.mark.parametrize("case", CHAPTERS, ids=[f"{i:02d}" for i in range(len(CHAPTERS))])
def test_a_chapter_without_its_own_title_has_the_book_as_its_venue(case: Chapter) -> None:
    parsed = parse_reference(case.raw)
    assert parsed.form == "chapter"
    assert parsed.title is None
    assert parsed.confidence >= MIN_CONFIDENCE
    assert _first(parsed) == case.first
    assert parsed.authors_truncated is case.truncated
    assert parsed.venue == case.book
    assert parsed.year == case.year
    assert parsed.pages == case.pages
    assert parsed.volume is None
    assert printed_as_chapter(case.raw) == parsed
    assert printed_without_title(case.raw) is None


@pytest.mark.parametrize(
    ("raw", "title"),
    [
        # A book: its title, not a chapter's book.
        (
            "C. W. Misner, K. S. Thorne, and J. A. Wheeler, Gravitation (Freeman, San Francisco, "
            "1973).",
            "Gravitation",
        ),
        # A chapter that prints its own title before the book.
        (
            "D. Hilbert, Die Grundlagen der Physik, in Nachrichten von der Gesellschaft der "
            "Wissenschaften zu Göttingen (Weidmann, Berlin, 1915), pp. 395–407.",
            "Die Grundlagen der Physik",
        ),
    ],
)
def test_books_and_titled_chapters_keep_their_titles(raw: str, title: str) -> None:
    parsed = parse_reference(raw)
    assert parsed.title == title
    assert parsed.form == "titled"
    assert printed_as_chapter(raw) is None


def test_two_references_run_together_are_not_read_as_one_chapter() -> None:
    raw = (
        "E. Goetz et al., in Gravitational Waves: Proceedings, of the 8th Edoardo Amaldi "
        "Conference, Amaldi, New York, 2009; E. Goetz and R. L. Savage Jr., Classical Quantum "
        "Gravity 27, 084024 (2010)."
    )
    parsed = parse_reference(raw)
    assert parsed.title is None
    assert parsed.form is None


def test_the_form_says_how_a_string_was_read() -> None:
    assert parse_reference(CASES[0].raw).form == "titled"
    assert parse_reference(UNTITLED[0].raw).form == "journal"
    assert parse_reference("Smith 2019").form is None
