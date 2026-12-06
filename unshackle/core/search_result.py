# the keyword arguments a peer's search result may carry beyond the positional five
OPTIONAL_SEARCH_FIELDS = ("image", "entitlement", "channel")


class SearchResult:
    def __init__(
        self,
        id_: str | int,
        title: str,
        description: str | None = None,
        label: str | None = None,
        url: str | None = None,
        image: str | None = None,
        entitlement: str | None = None,
        channel: str | None = None,
    ) -> None:
        """
        A search result for any title type a service can give.

        Parameters:
            id_: The search result's Title ID.
            title: The primary display text, for example the Title's Name.
            description: The secondary display text, for example the Title's Description or
                further title information.
            label: The tertiary display text. The `search` command shows it after the
                title as an informative label or tag, for example "unavailable", the
                title's price tag, or the region.
            url: A hyperlink to the search result or title's page.
            image: An optional URL to artwork or a poster image for the search result.
            entitlement: Whether the title is included in the viewer's plan, when known.
            channel: The partner channel carrying the title, when known.
        """
        if not isinstance(id_, (str, int)):
            raise TypeError(f"Expected id_ to be a {str} or {int}, not {type(id_)}")
        if not isinstance(title, str):
            raise TypeError(f"Expected title to be a {str}, not {type(title)}")
        if not isinstance(description, (str, type(None))):
            raise TypeError(f"Expected description to be a {str}, not {type(description)}")
        if not isinstance(label, (str, type(None))):
            raise TypeError(f"Expected label to be a {str}, not {type(label)}")
        if not isinstance(url, (str, type(None))):
            raise TypeError(f"Expected url to be a {str}, not {type(url)}")
        if not isinstance(image, (str, type(None))):
            raise TypeError(f"Expected image to be a {str}, not {type(image)}")
        if not isinstance(entitlement, (str, type(None))):
            raise TypeError(f"Expected entitlement to be a {str}, not {type(entitlement)}")
        if not isinstance(channel, (str, type(None))):
            raise TypeError(f"Expected channel to be a {str}, not {type(channel)}")

        self.id = id_
        self.title = title
        self.description = description
        self.label = label
        self.url = url
        self.image = image
        self.entitlement = entitlement
        self.channel = channel

    def to_dict(self) -> dict[str, str | int | None]:
        """The result as the REST API returns it. Each optional field is sent only when set."""
        result: dict[str, str | int | None] = {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "label": self.label,
            "url": self.url,
        }
        if self.image:
            result["image"] = self.image
        if self.entitlement is not None:
            result["entitlement"] = self.entitlement
        if self.channel is not None:
            result["channel"] = self.channel
        return result


__all__ = ("OPTIONAL_SEARCH_FIELDS", "SearchResult")
