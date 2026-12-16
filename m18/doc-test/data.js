// Из материалов урока. Обновить через interactive/golden_module18.py.
export const data = {
  "samples": [
    "aB cD eF",
    "ab",
    "ßab",
    "red FOX",
    "  aBc de  ",
    "прИвеТ мИр"
  ],
  "rows": [
    [
      {
        "method": "upper",
        "width": 2,
        "prompt": "# Return a copy of the string converted to uppercase.\n# first 2\n",
        "code": "s = input()\nprint(s.upper()[:2])",
        "status": "верно",
        "values": [
          "AB",
          "AB",
          "SS",
          "RE",
          "  ",
          "ПР"
        ]
      },
      {
        "method": "lower",
        "width": 2,
        "prompt": "# Return a copy of the string converted to lowercase.\n# first 2\n",
        "code": "s = input()\nprint(s.lower()[:2])",
        "status": "верно",
        "values": [
          "ab",
          "ab",
          "ßa",
          "re",
          "  ",
          "пр"
        ]
      },
      {
        "method": "strip",
        "width": 4,
        "prompt": "# Return a copy of the string with leading and trailing whitespace removed.\n# first 4\n",
        "code": "s = input()\nprint(s.strip()[:4])",
        "status": "верно",
        "values": [
          "aB c",
          "ab",
          "ßab",
          "red ",
          "aBc ",
          "прИв"
        ]
      },
      {
        "method": "swapcase",
        "width": 4,
        "prompt": "# Convert uppercase characters to lowercase and lowercase characters to uppercase.\n# first 4\n",
        "code": "s = input()\nprint(s.swapcase()[:4])",
        "status": "верно",
        "values": [
          "Ab C",
          "AB",
          "SSAB",
          "RED ",
          "  Ab",
          "ПРиВ"
        ]
      },
      {
        "method": "title",
        "width": 6,
        "prompt": "# Return a version of the string where each word is titlecased.\n# first 6\n",
        "code": "s = input()\nprint(s.title()[:6])",
        "status": "верно",
        "values": [
          "Ab Cd ",
          "Ab",
          "Ssab",
          "Red Fo",
          "  Abc ",
          "Привет"
        ]
      },
      {
        "method": "capitalize",
        "width": 6,
        "prompt": "# Return a capitalized version of the string.\n# first 6\n",
        "code": "s = input()\nprint(s.capitalize()[:6])",
        "status": "верно",
        "values": [
          "Ab cd ",
          "Ab",
          "Ssab",
          "Red fo",
          "  abc ",
          "Привет"
        ]
      }
    ],
    [
      {
        "method": "upper",
        "width": 2,
        "prompt": "# first 2\n",
        "code": "s =(s = input()\nprint(s.lower()[:2])",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "lower",
        "width": 2,
        "prompt": "# first 2\n",
        "code": "s =(s = input()\nprint(s.lower()[:2])",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "strip",
        "width": 4,
        "prompt": "# first 4\n",
        "code": "s = input()\ns = input()\nprint(s.title()[:4])",
        "status": "форма",
        "values": []
      },
      {
        "method": "swapcase",
        "width": 4,
        "prompt": "# first 4\n",
        "code": "s = input()\ns = input()\nprint(s.title()[:4])",
        "status": "форма",
        "values": []
      },
      {
        "method": "title",
        "width": 6,
        "prompt": "# first 6\n",
        "code": "s =(s = input()\nprint(s. = input()\nprint(s.capitalize()[:6])",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "capitalize",
        "width": 6,
        "prompt": "# first 6\n",
        "code": "s =(s = input()\nprint(s. = input()\nprint(s.capitalize()[:6])",
        "status": "синтаксис",
        "values": []
      }
    ],
    [
      {
        "method": "upper",
        "width": 2,
        "prompt": "# Make every cased letter a capital letter.\n# first 2\n",
        "code": "s = input()\nprint(s.capitalize()[:2])",
        "status": "вывод",
        "values": [
          "Ab",
          "Ab",
          "Ss",
          "Re",
          "  ",
          "Пр"
        ]
      },
      {
        "method": "lower",
        "width": 2,
        "prompt": "# Make every cased letter small.\n# first 2\n",
        "code": "s = input()\nprint(s = input()\nprint(s.title()[:2])",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "strip",
        "width": 4,
        "prompt": "# Remove whitespace at both ends.\n# first 4\n",
        "code": "s = input()\nprint(s = input()\nprint(s.title()[:4])",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "swapcase",
        "width": 4,
        "prompt": "# Flip the case of every letter.\n# first 4\n",
        "code": "s = input()\nprint(s = input()\nprint(s.title()[:4])",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "title",
        "width": 6,
        "prompt": "# Start each word with a capital and lowercase the rest.\n# first 6\n",
        "code": "s = input()\nprint(s.upper()[:6])",
        "status": "вывод",
        "values": [
          "AB CD ",
          "AB",
          "SSAB",
          "RED FO",
          "  ABC ",
          "ПРИВЕТ"
        ]
      },
      {
        "method": "capitalize",
        "width": 6,
        "prompt": "# Capitalize the first character and lowercase the rest.\n# first 6\n",
        "code": "s = input()\nprint(s.lower()[:6])",
        "status": "вывод",
        "values": [
          "ab cd ",
          "ab",
          "ßab",
          "red fo",
          "  abc ",
          "привет"
        ]
      }
    ],
    [
      {
        "method": "upper",
        "width": 2,
        "prompt": "# Return a copy of the string converted to uppercase.\n# first 2\n",
        "code": "",
        "status": "форма",
        "values": []
      },
      {
        "method": "lower",
        "width": 2,
        "prompt": "# Return a copy of the string converted to lowercase.\n# first 2\n",
        "code": "",
        "status": "форма",
        "values": []
      },
      {
        "method": "strip",
        "width": 4,
        "prompt": "# Return a copy of the string with leading and trailing whitespace removed.\n# first 4\n",
        "code": "  return x",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "swapcase",
        "width": 4,
        "prompt": "# Convert uppercase characters to lowercase and lowercase characters to uppercase.\n# first 4\n",
        "code": "  return x",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "title",
        "width": 6,
        "prompt": "# Return a version of the string where each word is titlecased.\n# first 6\n",
        "code": " return x 2",
        "status": "синтаксис",
        "values": []
      },
      {
        "method": "capitalize",
        "width": 6,
        "prompt": "# Return a capitalized version of the string.\n# first 6\n",
        "code": "  ",
        "status": "форма",
        "values": []
      }
    ]
  ]
};
