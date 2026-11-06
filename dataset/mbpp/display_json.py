

json_data = {
	"task_id": "Python/0",
	"prompt": "\n\ndef count_vowels(test_str):\n  \"\"\"\n  Write a function to count those characters which have vowels as their neighbors in the given string.\n  >>> count_vowels('bestinstareels')\n  7\n  >>> count_vowels('partofthejourneyistheend')\n  12\n  >>> count_vowels('amazonprime')\n  5\n  \"\"\"\n",
	"canonical_solution": "  \n  res = 0\n  vow_list = ['a', 'e', 'i', 'o', 'u']\n  for idx in range(1, len(test_str) - 1):\n    if test_str[idx] not in vow_list and (test_str[idx - 1] in vow_list or test_str[idx + 1] in vow_list):\n      res += 1\n  if test_str[0] not in vow_list and test_str[1] in vow_list:\n    res += 1\n  if test_str[-1] not in vow_list and test_str[-2] in vow_list:\n    res += 1\n  return (res) ",
	"test": "\n\nMETADATA = {}\n\n\ndef check(candidate):\n    assert candidate('bestinstareels') == 7\n    assert candidate('partofthejourneyistheend') == 12\n    assert candidate('amazonprime') == 5\n\n",
	"text": "  Write a function to count those characters which have vowels as their neighbors in the given string.\n  >>> count_vowels('bestinstareels')\n  7\n  >>> count_vowels('partofthejourneyistheend')\n  12\n  >>> count_vowels('amazonprime')\n  5\n  ",
	"declaration": "\n\ndef count_vowels(test_str):\n",
	"example_test": "def check(count_vowels):\n    assert count_vowels('bestinstareels') == 7\n    assert count_vowels('partofthejourneyistheend') == 12\n    assert count_vowels('amazonprime') == 5\ncheck(count_vowels)\n",
	"buggy_solution": "\n    resl = 0\n    vow_list = ['a', 'e', 'i', 'o', 'u']\n    for idx in range(1, len(test_str) - 1):\n        if test_str[idx] not in vow_list and (test_str[idx - 1] in vow_list or test_str[idx + 1] in vow_list):\n      res += 1\n  if test_str[0] not in vow_list and test_str[1] in vow_list:\n    res += 1\n  if test_str[-1] not in vow_list and test_str[-2] in vow_list:\n    res += 1\n  return (res) ",
	"bug_type": "variable misuse",
	"failure_symptoms": "incorrect output",
	"entry_point": "count_vowels"
}

import pandas as pd


dataframe = pd.DataFrame([json_data])
print(dataframe.to_string(index=False))

