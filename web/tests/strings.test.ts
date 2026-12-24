import { expect, it } from "vitest";
import strings from "../src/strings.json";

it.each(Object.entries(strings))("%s is complete in both languages", (_, { en, ca }) => {
  expect(en.trim()).not.toBe("");
  expect(ca.trim()).not.toBe("");
  const slots = (text: string): string[] => (text.match(/\{\w+\}/g) ?? []).sort();
  expect(slots(ca)).toEqual(slots(en));
});
