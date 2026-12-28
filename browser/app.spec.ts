import { test, expect } from "@playwright/test";
import { capture, downloads, layout, theme } from "./check";
test("visual search, evidence, sample picker and image upload", async ({
  page,
  request,
}, info) => {
  const meta = await (await request.get("/meta")).json();
  await page.goto("/");
  const cards = page.locator(".results .tile");
  await expect(cards).toHaveCount(6);
  await capture(page, info.project.name);
  expect(
    await page.evaluate(() =>
      Array.from(document.images).every((img) => img.naturalWidth > 0),
    ),
  ).toBe(true);
  const src = (await page.locator("figure img").getAttribute("src"))!;
  const r = await (
    await request.get("/search/sample/" + src.split("/").pop() + "?k=6")
  ).json();
  await expect(cards.first()).toContainText(r.hits[0].score.toFixed(3));
  await downloads(page, meta.run_id);
  await cards.first().click();
  await expect(page.getByRole("dialog")).toContainText("Similarity evidence");
  await expect(
    page.getByRole("link", { name: "View at The Met" }),
  ).toHaveAttribute("href", r.hits[0].item.object_url);
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Samples", exact: true }).click();
  await page.getByLabel("Sample category").selectOption("timepieces");
  await page.locator("dialog .tile").first().click();
  await page.getByLabel("Matching method").selectOption("color_hist");
  await page.getByLabel("Search within").selectOption("ceramics");
  await page.getByRole("combobox", { name: "Results" }).selectOption("3");
  await expect(cards).toHaveCount(3);
  await expect(page.getByText(/3 of 17 objects/)).toBeVisible();
  const upload = page.locator("input[type=file]");
  await upload.setInputFiles({
    name: "invalid.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("invalid"),
  });
  await expect(page.getByRole("alert")).toContainText("5 MiB");
  const response = page.waitForResponse((r) =>
    r.url().endsWith("/search/upload"),
  );
  await upload.setInputFiles({
    name: "example.webp",
    mimeType: "image/webp",
    buffer: await (await request.get(src)).body(),
  });
  expect((await response).status()).toBe(200);
  await expect(cards).toHaveCount(3);
  await page.getByText("Clear upload").click();
  await expect(cards).toHaveCount(3);
  await theme(page);
});
test("browse by category and check retrieval quality", async ({
  page,
  request,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Collection" }).click();
  await page.getByLabel("Object set").selectOption("query");
  await page.getByLabel("Category").selectOption("botanical");
  await expect(page.locator(".collection .tile")).toHaveCount(7);
  await page.getByRole("searchbox").fill("no-matches-111111");
  await expect(page.getByText("0 objects found")).toBeVisible();
  await page.getByRole("searchbox").fill("");
  await page.locator(".collection .tile").first().click();
  await page.getByText("Use as reference").click();
  await expect(page.locator("aside .chip")).toHaveText("Botanical");
  await page.getByRole("button", { name: "Evaluation" }).click();
  const data = await (await request.get("/evaluation")).json();
  await expect(page.locator("tbody tr")).toHaveCount(data.leaderboard.length);
  await page.getByRole("button", { name: "recall@5" }).click();
  await expect(page.locator(".score").first()).toContainText(
    data.leaderboard[0]["recall@5"].toFixed(4),
  );
  await layout(page);
});
