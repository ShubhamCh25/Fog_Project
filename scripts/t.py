import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

cm = np.array([[77,14],[16,43]])   # ✅ FIX

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.show()