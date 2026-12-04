import js from "@eslint/js";
import ts from "typescript-eslint";
import react from "eslint-plugin-react";
import hooks from "eslint-plugin-react-hooks";
import refresh from "eslint-plugin-react-refresh";
import perf from "eslint-plugin-react-perf";
import a11y from "eslint-plugin-jsx-a11y";
import sonar from "eslint-plugin-sonarjs";
import prettier from "eslint-config-prettier";
import * as ahara from "@ahara/standards/eslint-rules";

export default ts.config(
  js.configs.recommended,
  ...ts.configs.recommendedTypeChecked,
  {
    files: ["src/**/*.{ts,tsx}"],
    languageOptions: { parserOptions: { project: "./tsconfig.json" } },
    plugins: {
      react,
      "react-hooks": hooks,
      "react-refresh": refresh,
      "react-perf": perf,
      "jsx-a11y": a11y,
      sonarjs: sonar,
      ahara: { rules: ahara },
    },
    rules: {
      ...hooks.configs.recommended.rules,
      ...a11y.configs.recommended.rules,
      "react/jsx-key": "error",
      "react-refresh/only-export-components": "warn",
      "sonarjs/no-identical-expressions": "error",
      "ahara/noInlineStyles": "error",
      "ahara/noDirectFetch": "error",
      "ahara/noEscapeHatches": "error",
      "ahara/noJsFileExtension": "error",
      "ahara/noNonVitestTesting": "error",
      "ahara/maxJsxProps": "warn",
      "ahara/noManualAsyncState": "warn",
      "ahara/noManualExpandState": "warn",
      "ahara/noManualViewHeader": "warn",
      "ahara/noDirectStoreImport": "warn",
      "ahara/noRawUndefinedUnion": "warn",
      complexity: ["error", 10],
      "max-depth": ["warn", 4],
      "max-lines": ["error", { max: 400, skipBlankLines: true, skipComments: true }],
      "max-lines-per-function": ["error", { max: 75, skipBlankLines: true, skipComments: true }],
    },
  },
  prettier
);
